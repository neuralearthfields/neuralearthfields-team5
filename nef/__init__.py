"""Neural Earth Fields experiments: logits = head(Emb), Emb = NN(PE(x)).

nef.pe       positional encodings PE        (--pe)
nef.nets     networks NN -> embedding Emb   (--net)
nef.methods  training methods / losses      (--method)
nef.model    Model = PE + NN + linear head, build/load/export
nef.config   CLI flags, presets, run names
nef.data     WorldCover points
"""
