import xii.assembler.trace_assembly
import xii.assembler.transpose_trace_assembly
import xii.assembler.average_assembly
import xii.assembler.flux_average_assembly
import xii.assembler.restriction_assembly
import xii.assembler.extension_assembly
import xii.assembler.injection_assembly
import xii.assembler.surface_mean_assembly
import xii.assembler.gradient_point_trace_assembly
import xii.assembler.point_trace_assembly
import xii.assembler.patch_average_assembly
import xii.assembler.mean_assembly

from xii.linalg.matrix_utils import is_number, identity_matrix
from xii.assembler.ufl_utils import form_arity
from xii.linalg.list_utils import shape_list, reshape_list, flatten_list

from block import block_vec, block_mat
from ufl_legacy.form import Form
import dolfin as df
import numpy as np


def assemble(form):
    '''Assemble multidimensional form'''
    # In the base case we want to fall trough the custom assemblers
    # for trace/average/restriction problems until something that 
    # dolfin can handle (hopefully)
    modules = (xii.assembler.trace_assembly,        # To Codimension 1
               xii.assembler.transpose_trace_assembly,        # To Codimension 1
               xii.assembler.average_assembly,      # To Codimension 2 via surface of bding curve
               xii.assembler.flux_average_assembly,
               xii.assembler.patch_average_assembly,
               xii.assembler.mean_assembly,
               # xii.assembler.extension_assembly,    # From dim 1 to 2
               xii.assembler.point_trace_assembly,
               xii.assembler.gradient_point_trace_assembly,               
               xii.assembler.surface_mean_assembly,
               xii.assembler.restriction_assembly,
               xii.assembler.injection_assembly)  # Between Codimension 0

    names = ('trace', 'transpose_trace', 'average', 'flux_average', 'patch_average', 'mean',
             'point_trace', 'gradient_point_trace',
             'surface_mean', 'restriction', 'injection')

    if isinstance(form, Form):
        arity = form_arity(form)
        # Try with our reduced assemblers
        for name, module in zip(names, modules):
            #try:
            tensor = module.assemble_form(form, arity)
            #except:
            #    tensor = None
            if tensor is not None:
                return tensor
        # Fallback
        tensor = custom_assemble(form)
        if tensor is not None:
            return tensor

        return df.assemble(form)

    # We might get number
    if is_number(form): return form

    shape = shape_list(form)

    # Recurse
    blocks = reshape_list(list(map(assemble, flatten_list(form))), shape)
    
    return (block_vec if len(shape) == 1 else block_mat)(blocks)


def custom_assemble(form):
    '''Do something special for dc'''
    arguments = form.arguments()

    if all(arg.function_space().ufl_element().family() == 'Real' for arg in arguments):

        shape, = set(arg.ufl_shape for arg in arguments)
        if shape == ():
            size = 1
        else:
            size = np.prod(shape)
        
        all_integrals = set(form.integrals())
        custom_integrals = set(form.integrals_by_type('custom'))
        if custom_integrals and custom_integrals == all_integrals:
            return identity_matrix(size)
            
    return None
    
