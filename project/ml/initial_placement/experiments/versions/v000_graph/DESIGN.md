# v000_graph

This CPU baseline learns normalized block centers from the original FloorSet-Lite
training rectangles. The model aggregates weighted block neighbors and uses pin,
area and allowed geometry features. The training target is the reference center
of each movable block, and the objective is Smooth L1. A decoded layout uses
square movable soft blocks, original fixed dimensions and original preplacements.
The decoder places blocks greedily near the predicted centers without overlaps.

The initial dataset is one original shard with 73-block layouts. The experiment
validates the data, training, checkpoint, inference and evaluation interfaces.
MIB, grouping, boundary objectives and learned shapes remain open.
