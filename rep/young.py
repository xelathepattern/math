import numpy as np
import itertools


#an element \sum_{i=0}^n k_i g_i in K[G] will be stored as ((k_i,g_i))_{i=0}^n
#a_\lambda = \sum_{g \in P} e_g where P preserves columns of the young tableau
#b_\lambda = \sum_{h \in Q} sgn(h) e_h where Q preserves rows of the young tableau
#c_\lambda = a_\lambda b_\lambda = \sum_{g \in P, h \in Q} sgn(h) e_{gh}
#to compute column preservers: these are just products of individual permutations of the columns of the young tableau. so we need to know what numbers are in each column
#likewise for rows

def compose(perm1:list[int], perm2:list[int]):
    #this only works if these permutations are written as permutations of the standard (1,2,...n).
    out = []
    for i in range(len(perm2)):
        out.append(perm1[perm2[i]])
    
    return out


def all_perms(nums:list[int]):
    #this will return all the perms of nums even if nums is not the standard (1,2,...n)
    perms = []
    n = len(nums)
    for i in range(n):
        next_part_perms = all_perms(nums[:i]+nums[i+1:])
        for next_part_perm in next_part_perms:
            perm=[i]
            perm.append(*next_part_perm)
            perms.append(perm)

    return perms

def young_col(partition:list[int], col_i:int):
    col = []
    running = 0
    for k in partition:
        if k > col_i:
            next_ = running + col_i
            col.append(next_)
            running += k
        else:
            break

    return col

def young_row(partition:list[int], row_i:int):
    return list(range(sum(partition[:row_i]), sum(partition)))

def young_col_stabs(partition:list[int]):
    cols = []
    col_stab_perm_sets = []
    for i in range(partition[0]): #first element of partition is longest and thus gives number of columns
        col = young_col(partition, i)
        cols.append(col)
        col_stab_perm_sets.append(all_perms(col))
        

    col_stab_perm_unmults = itertools.product(col_stab_perm_sets)
    
    col_stabs = []
    for unmult_perm_tuple in col_stab_perm_unmults:
        #the permutations are disjoint.
        #at this stage we have something like ((3,1,5),(4,2))
        col_stab = []
        for i in range(sum(partition)):
            for j in range(len(cols)):
                if i in cols[j]:
                    break
            else:
                assert(False) #we should have found the index in some column

            #since i is in the j column, we ask the perm of the jth column where to send i
            col_stab.append(unmult_perm_tuple[j][cols[j].index(i)]) #we need the cols[j].index(i) business because we have (3,1,5) representing the map sending (1,3,5) to (3,1,5) (that is, this isn't a permutation of the standard (1,2,...,n)).
    
        col_stabs.append(col_stab)

    return col_stabs

def young_row_stabs(partition:list[int]):
    #this is easier than the col_stabs since the smaller permutations are of numbers in the right order. that is, if we have e.g. 6 = 3+2+1 with young tableau
    #1 2 3
    #4 5
    #6
    #then the row stabilizers come from permuting (1,2,3), (4,5), (6) separately. Now such a list of permutations will look like (2,1,3), (5,4), (6), so concatenation actually just works.
    rows = []
    row_stab_perm_sets = []
    for i in range(len(partition)):
        row = young_row(partition, i)
        rows.append(row)
        row_stab_perm_sets.append(all_perms(row))
        

    row_stab_perm_unmults = itertools.product(row_stab_perm_sets)
    
    row_stabs = []
    for unmult_perm_tuple in row_stab_perm_unmults:
        row_stab = []
        for perm in unmult_perm_tuple:
            row_stab.append(*perm)
        row_stabs.append(row_stab)

    return row_stabs 

def main():
    partition = [3,2,1]
    cols = [young_col(partition, i) for i in range(3)]
    rows = [young_row(partition, i) for i in range(3)]
    col_stabs = young_col_stabs(partition)
    row_stabs = young_row_stabs(partition)
    return cols, rows, col_stabs, row_stabs        
