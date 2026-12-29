#include "Kernals/sdpa.h"
#include "Core/Autograd.h"
#include "Core/AxisCopy.h"
#include "Core/Memory.h"
#include "Core/Autocast.h"
#include "Core/Device.h"
#include "Core/TensorDispatch.h"
#include "Fusion/Fusion.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace elman {
namespace {
void require(bool value, const char* message) { if (!value) throw std::invalid_argument(message); }
int bits(float value) { int result; std::memcpy(&result,&value,4); return result; }
Shape batch_shape(const Shape& a, const Shape& b) {
    Shape shape(std::max(a.size(),b.size()),1);
    for(size_t i=0;i<shape.size();++i) {
        int x=i<a.size()?a[a.size()-i-1]:1, y=i<b.size()?b[b.size()-i-1]:1;
        require(x==y || x==1 || y==1,"SDPA shapes do not broadcast");
        shape[shape.size()-i-1]=x==1?y:x;
    }
    return shape;
}
Tensor scalar(double value, const Tensor& like) {
    return like.dtype()==DType::Float64 ? Tensor::from_double_data({}, {value},like.backend()) :
        cast(Tensor::from_data({}, {float(value)},like.backend()),like.dtype());
}
Tensor sum_to(Tensor value, const Shape& shape) {
    while(value.shape().size()>shape.size()) value=sum(value,0);
    for(int d=0;d<int(shape.size());++d) if(shape[d]==1 && value.shape()[d]!=1) value=sum(value,d,true);
    return reshape(value,shape);
}
Tensor left_transposed(const Tensor& a, const Tensor& b) {
    Shape shape=batch_shape(Shape(a.shape().begin(),a.shape().end()-2),Shape(b.shape().begin(),b.shape().end()-2));
    shape.push_back(a.shape().back()); shape.push_back(b.shape().back());
    return dispatch_tensor("matmul",shape,{a,b},{0,0,1},DType::Float32);
}
Tensor repeat_heads(const Tensor& value,int heads) {
    Shape shape=value.shape(); const size_t axis=shape.size()-3;
    if(shape[axis]==heads) return value;
    require(shape.size()<8,"SDPA GQA expansion requires rank below eight");
    Shape expanded=shape; expanded.insert(expanded.begin()+axis+1,heads/shape[axis]); shape[axis]=heads;
    return reshape(expand(unsqueeze(value,int(axis)+1),expanded),shape);
}
// Long attention keeps only Q, K, V and the optional mask. Recompute one
// query tile during the VJP instead of retaining a square probability tensor.
struct QueryTiles {
    Shape scores;
    int rows, columns, tile;
    double scale, probability;
    bool causal;
    uint32_t seed;

    Tensor mask_rows(const Tensor& mask, int first, int end) const {
        if (mask.defined() && mask.shape().size() >= 2 && mask.shape()[mask.shape().size() - 2] != 1) {
            return slice(mask, -2, first, end);
        }
        return mask;
    }

    Tensor weights(const Tensor& q, const Tensor& k, const Tensor& mask, int first) const {
        Shape shape = scores;
        const int count = q.shape()[q.shape().size() - 2];
        shape[shape.size() - 2] = count;
        Tensor logits = matmul_transposed(q, k);
        if (logits.shape() != shape) {
            logits = expand(logits, shape);
        }
        if (q.backend() == Backend::CUDA && q.dtype() == DType::Float32 && fusion::enabled() && columns <= 1024) {
            // Dropout is replayed separately with the full logical counter.
            return dispatch_tensor("sdpa_weights", shape, {logits, mask},
                                   {bits(float(scale)), int(causal), 0, 0, 0, first, 1});
        }
        if (scale != 1.) {
            logits = mul(logits, scale);
        }
        if (causal || (mask.defined() && mask.dtype() == DType::Bool)) {
            const Tensor allowed = causal ? tril(Tensor::ones({count, columns}, q.backend(), false, DType::Bool), first) : mask;
            logits = where(allowed, logits, scalar(-std::numeric_limits<double>::infinity(), q));
        } else if (mask.defined()) {
            logits = add(logits, mask);
        }
        return masked_softmax(logits);
    }

    Tensor drop(const Tensor& x, int first, bool backward) const {
        if (probability == 0) {
            return x;
        }
        std::vector<int> attributes{int(seed), 0, bits(float(probability)), 1, 0, 0, 0, 0, 1, int(backward),
                                    first, x.shape()[x.shape().size() - 2], rows, columns};
        std::memcpy(attributes.data() + 4, &probability, sizeof(probability));
        return dispatch_tensor("dropout", x.shape(), {x}, attributes, x.dtype());
    }

    Tensor forward(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask) const {
        graph::RecordingGuard no_grad;
        Shape shape = scores;
        shape.back() = v.shape().back();
        Tensor result = Tensor::zeros(shape, q.backend(), false, q.dtype());
        for (int first = 0; first < rows; ) {
            const int end = first + std::min(tile, rows - first);
            const Tensor p = weights(slice(q, -2, first, end), k, mask_rows(mask, first, end), first);
            const Tensor output = matmul(drop(p, first, false), v);
            detail::write_axis(result, output, int(shape.size()) - 2, first);
            first = end;
        }
        return result;
    }

    void backward(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask, const Tensor& g) const {
        Tensor dq, dm;
        if (q.requires_grad()) {
            dq = Tensor::zeros(q.shape(), q.backend(), false, q.dtype());
        }
        const bool split_mask = mask.requires_grad() && mask.shape().size() >= 2 && mask.shape()[mask.shape().size() - 2] != 1;
        if (split_mask) {
            dm = Tensor::zeros(mask.shape(), mask.backend(), false, mask.dtype());
        }
        for (int first = 0; first < rows; ) {
            const int end = first + std::min(tile, rows - first);
            const Tensor part = slice(q, -2, first, end);
            const Tensor dy = slice(g, -2, first, end);
            const Tensor m = mask_rows(mask, first, end);
            const Tensor p = weights(part, k, m, first);
            if (v.requires_grad()) {
                const Tensor dv = matmul(transpose(drop(p, first, false), -2, -1), dy);
                autograd::accumulate(v, sum_to(dv, v.shape()));
            }
            if (q.requires_grad() || k.requires_grad() || mask.requires_grad()) {
                const Tensor dp = drop(matmul_transposed(dy, v), first, true);
                Tensor ds = autograd::softmax_gradient(p, dp, -1);
                if (mask.requires_grad()) {
                    const Tensor grad = sum_to(ds, m.shape());
                    if (split_mask) {
                        detail::write_axis(dm, grad, int(dm.shape().size()) - 2, first);
                    } else {
                        autograd::accumulate(mask, grad);
                    }
                }
                if (scale != 1. && (q.requires_grad() || k.requires_grad())) {
                    ds = mul(ds, scale);
                }
                if (q.requires_grad()) {
                    detail::write_axis(dq, sum_to(matmul(ds, k), part.shape()), int(dq.shape().size()) - 2, first);
                }
                if (k.requires_grad()) {
                    autograd::accumulate(k, sum_to(matmul(transpose(ds, -2, -1), part), k.shape()));
                }
            }
            first = end;
        }
        if (dq.defined()) {
            autograd::accumulate(q, dq);
        }
        if (dm.defined()) {
            autograd::accumulate(mask, dm);
        }
    }
};

}

Tensor scaled_dot_product_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                                    const Tensor& mask, double dropout_p, bool is_causal,
                                    std::optional<double> scale, bool enable_gqa, uint32_t seed) {
    require(query.defined() && key.defined() && value.defined(),"SDPA requires Q, K and V");
    require(query.shape().size()>=2 && key.shape().size()>=2 && value.shape().size()>=2,"SDPA requires rank at least two");
    require(query.dtype()==key.dtype() && query.dtype()==value.dtype() &&
            (query.dtype()==DType::Float32 || query.dtype()==DType::Float64 || is_narrow_float(query.dtype())),"SDPA requires matching Float32, Float64, Float16 or BFloat16 inputs");
    require(query.backend()==key.backend() && query.backend()==value.backend() && query.device()==key.device() && query.device()==value.device(),"SDPA inputs must share a device");
    require(std::isfinite(dropout_p) && dropout_p>=0 && dropout_p<=1,"SDPA dropout probability must be in [0,1]");
    require(!(is_causal && mask.defined()),"SDPA causal and explicit masks are mutually exclusive");
    require(query.shape().back()>0 && query.shape().back()==key.shape().back() &&
            key.shape()[key.shape().size()-2]==value.shape()[value.shape().size()-2],"SDPA Q/K dimensions or K/V sequence lengths differ");
    if(mask.defined()) require(mask.backend()==query.backend() && mask.device()==query.device() &&
        (mask.dtype()==DType::Bool || mask.dtype()==query.dtype()),"SDPA mask must be Boolean or match the input dtype and device");
    DeviceScope owner(query.backend(),query.device());
    // Select accumulation precision once for the whole composite operation.
    AutocastScope compute(DType::Float32);
    // Widen before repeating heads so their gradients are summed before
    // the single cast back to the original K/V storage.
    const DType storage = query.dtype();
    const DType work = is_narrow_float(storage) ? DType::Float32 : storage;
    Tensor q = cast(query, work), k = cast(key, work), v = cast(value, work);
    if(enable_gqa) {
        require(q.shape().size()>=3 && k.shape().size()>=3 && v.shape().size()>=3,"SDPA GQA needs a head dimension");
        const int h=q.shape()[q.shape().size()-3], kh=k.shape()[k.shape().size()-3], vh=v.shape()[v.shape().size()-3];
        require(kh>0 && kh==vh && h%kh==0,"SDPA GQA requires Hq divisible by matching K/V heads");
        k=repeat_heads(k,h); v=repeat_heads(v,h);
    }
    Shape batch=batch_shape(batch_shape(Shape(q.shape().begin(),q.shape().end()-2),Shape(k.shape().begin(),k.shape().end()-2)),
                            Shape(v.shape().begin(),v.shape().end()-2));
    const int rows=q.shape()[q.shape().size()-2], columns=k.shape()[k.shape().size()-2];
    Shape scores_shape=batch; scores_shape.push_back(rows); scores_shape.push_back(columns);
    if(mask.defined()) require(batch_shape(mask.shape(),scores_shape)==scores_shape,"SDPA mask does not broadcast to attention weights");
    if (dropout_p == 1.) {
        // The output is identically zero. Forming dY @ V^T before masking
        // can overflow even though every derivative is exactly zero.
        batch.push_back(rows);
        batch.push_back(v.shape().back());
        const Tensor zero = Tensor::zeros(batch, query.backend(), false, storage);
        return graph::tracked(zero, {query, key, value, mask}, [query, key, value, mask](const Tensor&) {
            for (const Tensor& input : {query, key, value, mask}) {
                if (input.defined() && input.requires_grad()) {
                    autograd::accumulate(input, Tensor::zeros(input.shape(), input.backend(), false, input.dtype()));
                }
            }
        });
    }
    const double factor=scale.value_or(1./std::sqrt(double(q.shape().back())));
    const size_t plane = checked_memory_mul(shape_element_count(batch), size_t(columns));
    const size_t count = checked_memory_mul(plane, size_t(rows));
    // Keep short fused attention intact. Bound live score rows for longer
    // sequences even when the hypothetical full matrix exceeds Int32.
    constexpr size_t max_tile_elements = 1024 * 1024;
    if (rows > 1 && count > max_tile_elements && (q.backend() != Backend::Metal || dropout_p == 0)) {
        const int tile = int(std::max<size_t>(1, std::min<size_t>(128, max_tile_elements / plane)));
        const Tensor m = mask.defined() && mask.dtype() != DType::Bool ? cast(mask, work) : mask;
        const QueryTiles plan{scores_shape, rows, columns, tile, factor, dropout_p, is_causal, seed};
        Tensor result = plan.forward(q, k, v, m);
        result = graph::tracked(result, {q, k, v, m}, [plan, q, k, v, m](const Tensor& g) {
            plan.backward(q, k, v, m, g);
        });
        return cast(result, storage);
    }
    shape_element_count(scores_shape);
    if(q.backend()==Backend::CUDA && storage==DType::Float32 && fusion::enabled() && count && columns<=1024 && count<=size_t(INT32_MAX)/2) {
        Tensor scores=matmul_transposed(q,k);
        if(scores.shape()!=scores_shape) scores=expand(scores,scores_shape);
        float threshold=float(dropout_p);
        if(double(threshold)<dropout_p) threshold=std::nextafter(threshold,1.f);
        std::vector<int> attrs{bits(float(factor)),int(is_causal),int(seed),bits(threshold),bits(1.f/float(1-dropout_p))};
        Tensor packed=dispatch_tensor("sdpa_weights",{int(count*2)},{scores,mask},attrs);
        Tensor probability=contiguous_view(packed,scores_shape), dropped=contiguous_view(packed,scores_shape,count);
        Tensor output=matmul(dropped,v);
        attrs[sdpa_attr::dropout_scale]=bits(float(1./(1-dropout_p)));
        // Saved probabilities own the state required by the standard SDPA VJP.
        return graph::tracked(output.detach(),{q,k,v,mask},[q,k,v,mask,probability,dropped,attrs,factor](const Tensor& g) {
            if(v.requires_grad()) autograd::accumulate(v,sum_to(left_transposed(dropped,g),v.shape()));
            if(q.requires_grad() || k.requires_grad() || mask.requires_grad()) {
                Tensor dp=matmul_transposed(g,v);
                if(dp.shape()!=probability.shape()) dp=expand(dp,probability.shape());
                std::vector<int> parameters=attrs;
                if(mask.requires_grad()) parameters[sdpa_attr::scale]=bits(1.f);
                Tensor ds=dispatch_tensor("sdpa_gradient",probability.shape(),{probability,dp},parameters);
                if(mask.requires_grad()) { autograd::accumulate(mask,sum_to(ds,mask.shape())); ds=mul(ds,factor); }
                if(q.requires_grad()) autograd::accumulate(q,sum_to(matmul(ds,k),q.shape()));
                if(k.requires_grad()) autograd::accumulate(k,sum_to(left_transposed(ds,q),k.shape()));
            }
        });
    }
    Tensor scores=mul(matmul_transposed(q,k),factor);
    if(scores.shape()!=scores_shape) scores=expand(scores,scores_shape);
    if(is_causal) {
        Tensor allowed=tril(Tensor::ones({rows,columns},q.backend(),false,DType::Bool));
        scores=where(allowed,scores,scalar(-std::numeric_limits<double>::infinity(),q));
    } else if(mask.defined()) {
        scores=mask.dtype()==DType::Bool ? where(mask,scores,scalar(-std::numeric_limits<double>::infinity(),q)) : add(scores,cast(mask,q.dtype()));
    }
    Tensor weights = scores;
    if (columns) {
        // Replay the same mask in the backward pass as in the tiled path.
        const QueryTiles plan{scores_shape, rows, columns, rows, factor, dropout_p, is_causal, seed};
        const Tensor p = masked_softmax(scores.detach());
        const Tensor dropped = plan.drop(p, 0, false);
        weights = graph::tracked(dropped.detach(), {scores}, [scores, p, plan](const Tensor& g) {
            autograd::accumulate(scores, autograd::softmax_gradient(p, plan.drop(g, 0, true), -1));
        });
    }
    return cast(matmul(weights, v), storage);
}

Tensor masked_softmax(const Tensor& logits) {
    const int width = logits.shape().back();
    if (logits.dtype() == DType::Float32 && width > 0 &&
        (logits.backend() == Backend::CPU ||
         (logits.backend() == Backend::CUDA && fusion::enabled() && width <= 1024))) {
        return dispatch_tensor("sdpa_weights", logits.shape(), {logits, {}}, {bits(1.f), 0, 0, 0, 0, 0, 1});
    }
    const Tensor valid = ne(max(logits, -1, true), scalar(-std::numeric_limits<double>::infinity(), logits));
    return where(valid, softmax(logits, -1), scalar(0, logits));
}

Tensor autograd::softmax_gradient(const Tensor& p, const Tensor& upstream, int axis) {
    const int rank = int(p.shape().size());
    if (rank >= 2 && (axis == -1 || axis == rank - 1) && p.shape().back() > 0 &&
        p.dtype() == DType::Float32 && upstream.dtype() == DType::Float32 &&
        (p.backend() == Backend::CPU || (p.backend() == Backend::CUDA && fusion::enabled() && p.shape().back() <= 1024))) {
        return dispatch_tensor("sdpa_gradient", p.shape(), {p, upstream}, {bits(1.f), 0, 0, 0, bits(1.f)});
    }
    // Exclude zero-probability entries before the row dot product, not
    // just afterwards. Otherwise a single 0 * Inf contaminates every key.
    const Tensor zero = scalar(0., p);
    const Tensor active = ne(p, zero);
    const Tensor gradient = where(active, upstream, zero);
    const Tensor dot = sum(mul(gradient, p), axis, true);
    return where(active, mul(p, sub(gradient, dot)), zero);
}

void validate_sdpa_stage(bool backward, const BufferPtr& output, const std::vector<BufferPtr>& inputs, const KernelParams& p) {
    const bool cpu = output->backend == Backend::CPU;
    require((output->backend == Backend::CUDA || cpu) && output->dtype == DType::Float32,
            "Invalid SDPA stage backend or dtype");
    require(inputs.size() >= 2 && inputs[0]->dtype == DType::Float32, "Invalid SDPA stage inputs");
    const int rank = p.input_rank(KernelInput::A);
    require(rank >= 2 && rank <= 8 && p.input_shape(KernelInput::A, rank - 1) > 0 &&
            (cpu || p.input_shape(KernelInput::A, rank - 1) <= 1024), "Unsupported SDPA stage width");
    const int only_weights = p.attribute(sdpa_attr::weights_only);
    const int offset = p.attribute(sdpa_attr::query_offset);
    require((only_weights == 0 || only_weights == 1) && offset >= 0 && (!offset || only_weights) &&
            !(backward && only_weights), "Invalid SDPA tile attributes");
    if (cpu) {
        require(p.attribute(sdpa_attr::scale) == bits(1.f) && p.attribute(sdpa_attr::threshold) == 0 &&
                (backward ? p.attribute(sdpa_attr::dropout_scale) == bits(1.f) :
                 only_weights && !inputs[1] && !p.attribute(sdpa_attr::causal) && !offset),
                "CPU softmax stages require pre-scaled inputs and no internal mask or dropout");
    }
    const bool packed = !backward && !only_weights;
    require(output->count == inputs[0]->count * (packed ? 2u : 1u), "SDPA stage output size mismatch");
    if (!packed) {
        require(p.output_rank() == rank, "Invalid SDPA result rank");
        for (int i = 0; i < rank; ++i) {
            require(p.output_shape(i) == p.input_shape(KernelInput::A, i), "Invalid SDPA result dimensions");
        }
    }
    if (backward) {
        require(inputs[1] && inputs[1]->dtype == DType::Float32 && p.input_rank(KernelInput::B) == rank,
                "Invalid SDPA probability gradient");
        for (int i = 0; i < rank; ++i) {
            require(p.output_shape(i) == p.input_shape(KernelInput::B, i), "Invalid SDPA gradient dimensions");
        }
    } else if (inputs[1]) {
        require(inputs[1]->dtype == DType::Bool || inputs[1]->dtype == DType::Float32, "Invalid SDPA mask dtype");
        const int mr = p.input_rank(KernelInput::B);
        require(mr <= rank, "Invalid SDPA mask rank");
        for (int i = 0; i < mr; ++i) {
            require(p.input_shape(KernelInput::B, i) == 1 ||
                    p.input_shape(KernelInput::B, i) == p.input_shape(KernelInput::A, rank - mr + i),
                    "Invalid SDPA mask shape");
        }
    } else {
        require(p.input_rank(KernelInput::B) < 0, "Missing SDPA mask");
    }
}
} // namespace elman
