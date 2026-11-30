"""Flow graphs deltaid ships: a segmenter run on one record, ready to be written as a model package.

``unet_segmenter.model.yaml`` — the picture prepared by the training example's own steps, the segmenter, and its
mask; beside them the entries an analysis reads (the logits and the encoder's deepest feature map).
``examples/package_unet.yaml`` writes it as a package with its stages.
"""
