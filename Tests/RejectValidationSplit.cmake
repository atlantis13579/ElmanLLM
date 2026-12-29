file(MAKE_DIRECTORY "${DIR}")
file(WRITE "${DIR}/tiny.txt" "aaaaaaaaaabbbbbbbbbb")
file(WRITE "${DIR}/tiny.graph" [=[
model(name = "Tiny", architecture = "tiny", task = "language_modeling", output_features = 2, characters = "ab");
function main(x : Tensor([-1, 1], dtype = Int32)) -> (output : Tensor([-1, 1, 2]))
{
    table = Parameter(shape = [2, 2], initializer = "zeros");
    return embedding(x, table);
}
]=])
file(WRITE "${DIR}/job.json" [=[
{"format":"elman.training","version":1,"model_name":"Tiny","model":"tiny.graph",
 "data":{"format":"character_text","path":"tiny.txt","train_fraction":0.5,"split":"validation"},
 "training":{"steps":1,"learning_rate":0.1,"optimizer":"sgd","batch_size":2},
 "output":{"metrics":"metrics.json","checkpoint":"latest.elman","best_checkpoint":"best.elman"}}
]=])
execute_process(COMMAND "${ELMAN}" train "${DIR}/job.json" --backend "${BACKEND}"
    RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(code EQUAL 0 OR NOT "${error}${output}" MATCHES "disjoint text splits")
    message(FATAL_ERROR "Unexpected validation split result ${code} ${output} ${error}")
endif()
