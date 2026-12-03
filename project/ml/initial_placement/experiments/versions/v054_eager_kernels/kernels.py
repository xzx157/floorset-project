"""Normalize tiny check buffers so solve never compiles a new Numba signature."""
import numpy as np
from ..v053_compiled_contacts.kernels import (
    reduce_pairs,group_components,contact_tree,group_tree,scatter_add,warmup,
)
from ..v052_compiled_geometry.kernels import _valid

def valid_layout(rectangles,areas,flags,known):
    r=np.asarray(rectangles)
    if r.shape!=(len(areas),4):return False
    # Python/Numba distinguish readonly and strided arrays. These small copies
    # preserve every FP64 value and reuse the already compiled writable-C core.
    return _valid(np.array(r,dtype=np.float64,copy=True,order='C'),
                  np.array(areas,dtype=np.float64,copy=True,order='C'),
                  np.array(flags,dtype=np.float64,copy=True,order='C'),
                  np.array(known,dtype=np.float64,copy=True,order='C'))
