#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 28 00:00:28 2024

@author: xela
"""


import numpy as np


def lie_alg(structure_mats_, name=None):  
    #effectively, a lie algebra is stored by storing the adjoint representation
    #each basis vector e_i is associated to a matrix c_{i,j}^k such that
    #[e_i, e_j] = c_{i,j}^k e_k
    
    class LieAlg: #!!!make subclass of ndarray
        structure_mats = structure_mats_
        shape = len(structure_mats)
          
        kill = calc_kill(structure_mats) 
        kill_inv = np.linalg.inv(kill)
        
        def __init__(self, vec):
            self.vec = np.array(vec)
        
        def __repr__(self):
            return self.vec.__repr__()
        
        def __mul__(self, other):
            out = np.zeros_like(other.vec)
            for i in range(self.shape):
                out += self.vec[i] * np.matmul(self.structure_mats[i], other.vec)                
            
            return LieAlg(out)
        
        def __eq__(self, value) -> bool:
            return self.vec == value.vec
        
        @property
        def dual(self):
            return self.kill_inv.dot(self.vec)

        def dot(self, other):
            return self.dot(self.kill.dot(other.dot))
         
        
    if name is not None:
        LieAlg.__name__ = name
    
    return LieAlg





def calc_structure(basis_mats):
    struct_n = len(basis_mats)
    structure_mats = []
    for i in range(len(basis_mats)):
        structure_mat_i = np.empty((struct_n,struct_n))
        basis_mat_i = basis_mats[i]
        for j in range(len(basis_mats)):
            basis_mat_j = basis_mats[j]
            commutator = basis_mat_i.dot(basis_mat_j) - basis_mat_j.dot(basis_mat_i)
            for k in range(len(basis_mats)):
                basis_mat_k = basis_mats[k]
                structure_mat_i[k,j] = np.vdot(basis_mat_k, commutator)/np.vdot(basis_mat_k, basis_mat_k)
        
        structure_mats.append(structure_mat_i)
    
    return structure_mats

def calc_kill(structure_mats):
    #killing form B(X,Y) = \tr(\textrm(ad)(X) \cdot \textrm(ad)(Y))
    #thus B_{ij} = c_{im}^n c_{jn}^m
    n = len(structure_mats)
    B = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            B[i,j] = np.trace(structure_mats[i].dot(structure_mats[j]))
             
    return B

def gram_schmidt(ortho_start, lin_indep_rest):
    #returns an ortho basis for the orthogonal complement
    
    orthos = ortho_start
    for k in range(len(lin_indep_rest)):
        running_next_vec = lin_indep_rest[k] 
        for j in range(k):
            running_next_vec -= orthos[j].dot(running_next_vec)/(orthos[j].dot(orthos[j]))
         
        orthos.append(running_next_vec)

    return orthos[len(ortho_start):]

def sln_basis(n):
    #dim n^2 - 1
    basis = []
    
    #cartan subalgebra basis (dim n - 1)
    for i in range(1,n):
        h_ij = np.zeros((n,n))
        h_ij[0,0] = 1
        h_ij[i,i] = -1
        
        basis.append(h_ij)
    
    
    #offdiagonal E_{i,j}'s.
    for i in range(n):
        for j in filter(lambda j,i=i: i!=j, range(n)):
            e_ij = np.zeros((n,n))
            e_ij[i,j] = 1
            
            basis.append(e_ij)
    
    return basis
 
def make_sln(n):
    basis = sln_basis(n)
    structure_mats = calc_structure(basis)
     
    return basis, lie_alg(structure_mats, name=f"sl{n}")



n = 2
(H,X,Y), sl2 = make_sln(2)
h,x,y = sl2([1,0,0]), sl2([0,1,0]), sl2([0,0,1])

n = 3
sl3_basis, sl3 = make_sln(3)
