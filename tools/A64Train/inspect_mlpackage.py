import coremltools as ct, sys
p = sys.argv[1]
m = ct.models.MLModel(p)
s = m.get_spec()
print('spec inputs', [(i.name, list(i.type.multiArrayType.shape), int(i.type.multiArrayType.dataType)) for i in s.description.input])
print('spec outputs', [(o.name, list(o.type.multiArrayType.shape), int(o.type.multiArrayType.dataType)) for o in s.description.output])
print('short', s.description.metadata.shortDescription)
print('specificationVersion', s.specificationVersion)
try:
    fn = s.mlProgram.functions['main']
    print('ops', len(fn.block.operations))
    from collections import Counter
    print(Counter(op.op_type for op in fn.block.operations).most_common(25))
except Exception as e:
    print('mlProgram inspect err', e)
