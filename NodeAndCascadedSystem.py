import qutip as qp
from numpy import pi, linspace, sqrt
import matplotlib.pyplot as plt

import numpy as np
import cmath as cm
import sympy as sp

from sympy.physics.quantum import TensorProduct
from copy import deepcopy

class Node:
    """
    Class of node which is a part of cascaded system.
    Needed methods: get_state, init_state, evolution_flag,
    """
    def __init__(self, node_type, **params):
        self.params = {
        'gammas_r': None,
        'gammas_nr': None,
        'detunings': None,
        'losses_after': None,
        'drives': None }

        self.params.update(params)
        self.SLH = None
        self.evolution_flag = False
        self.updated_SLH = None
        self.node_type = node_type
        self.dim = int(self.node_type[0])
        d = self.dim

        if self.node_type[1:] == 'LS':
            self.state = qp.basis(d)
            self.t_sp = sp.symbols('t', real=True, positive=True)
            self.omegas = [sp.symbols('\omega_{{{:}{:}}}'.format(i, i+1), real=True, positive=True) for i in range(d-1)]
            self.detunings = [sp.symbols('\delta_{{{:}{:}}}'.format(i, i+1), real=True, positive=True) for i in range(d-1)]
            self.gammas_r = [sp.symbols('\gamma_{{{:}{:}}}'.format(i+1,i), real=True, positive=True) for i in range(d-1)]
            self.drives = [sp.symbols('\Omega_{{{:}{:}}}'.format(i, i+1), real=True, positive=True) for i in range(d-1)]
            self.matrix_element_matrices = {}
            self.sigmas = {}
            self.mels_keys = ['s{:}{:}'.format(i,j) for i in range(d) for j in range(d)]
            for key in self.mels_keys:
                mat_draft = np.zeros((d,d), dtype=int)
                mat_draft[int(key[1]), int(key[2])] = 1
                self.matrix_element_matrices[key] = sp.Matrix(mat_draft)
                self.sigmas[key] = sp.symbols('\sigma_{{{:}{:}}}'.format(int(key[1]),int(key[2])))
        if self.node_type[1:] == 'pad':
            self.construct_SLH_triple()
            self.updated_SLH = self.SLH


    def __repr__(self):
        return 'Node(%s)'%(self.node_type)

    def get_parameters(self):
        return self.params

    def set_gammasr(self, gammas_r):
        self.params['gammas_r'] = gammas_r

    def construct_node_symbolic_hamiltonian(self):
        mem = self.matrix_element_matrices
        d = self.dim
        self._H_spin = sp.diag(*[sp.Add(*self.omegas[:i]) for i in range(d)])
        self._H_drive = sp.zeros(d,d)
        for i in range(d-1):
            self._H_drive = self._H_drive + (mem['s'+str(i)+str(i+1)] + mem['s'+str(i+1)+str(i)])*\
            self.drives[i]*sp.cos((self.omegas[i]-self.detunings[i])*self.t_sp).rewrite(sp.exp)
        self.H_symb = self._H_spin + self._H_drive
        return self.H_symb


    def construct_H_rotating_frame(self):
        d = self.dim
        t = self.t_sp
        U_r = sp.diag(*[sp.exp(sp.I*(sp.Add(*self.omegas[:i])-sp.Add(*self.detunings[:i]))*self.t_sp) for i in range(d)])
        self.H_rot = (U_r*(self.H_symb)*U_r.conjugate() - sp.I*U_r*sp.diff(U_r,t).conjugate()).expand()
        return self.H_rot

    def make_RWA(self):
        subs_wipe_fast = {sp.exp(2*sp.I*det*self.t_sp)*sp.exp(-2*sp.I*om*self.t_sp): 0 \
                          for det,om in zip(self.detunings, self.omegas)}
        subs_wipe_fast.update({sp.exp(-2*sp.I*det*self.t_sp)*sp.exp(2*sp.I*om*self.t_sp): 0\
                               for det,om in zip(self.detunings, self.omegas)})
        self.H_rot_rwa = self.H_rot.subs(subs_wipe_fast) - sp.diag(*[sp.Add(*self.detunings)/2 for i in range(self.dim)])
        return self.H_rot_rwa

    def construct_SLH_triple(self):
        '''
        It is supposed to have SLH triple for every node, yet there will be a method
        '''

        if self.node_type[1:] == 'LS':
            d = self.dim
            self.Id = sp.symbols('I_{:}'.format(d))
            self.S = self.Id
            self.L = sp.Matrix([[sp.sqrt(self.gammas_r[i])*self.sigmas['s{:}{:}'.format(i+1,i)]] for i in range(d-1)])
            self.H = self.H_rot_rwa

        if self.node_type[1:] == 'pad':
            d = self.dim
            self.S = sp.eye(d)
            self.L = sp.BlockMatrix([sp.zeros(d)])
            self.H = sp.zeros(d)
            self.H_rot_rwa = self.H

        self.SLH = (self.S, self.L, self.H)
        return self.SLH



class CascadedSpinSystem:
    """
    Implementing cascaded system with QutiP tools and calculating different properties.

    """

    def __init__(self, elements=None, **settings):
        self.N = 0
        self._settings={}
        if elements:
            self.nodes = [Node(el) for el in elements]
            self.N += len(elements)
        else:
            self.nodes = []
        if settings:
            self._settings.update(settings)

    def __repr__(self):
        str_repr = "CascSys: "
        for node in self.nodes:
            str_repr = str_repr + node.__repr__() + " --{:}--> ".format(node.params["gammas_r"])
        return str_repr

    def construct_node_from_element(dict_params, node_type='2LS'):
        pass

    def add_node(self, node, index='last'):
        if index == 'last':
            self.nodes.append(node)
        else:
            self.nodes.insert(index, node)
        self.N += 1

    def pop_node(self, index):
        self.N -= 1
        self.nodes.pop(index)

    def remove_node(self, node):
        self.N -= 1
        self.nodes.remove(node)

    def scan_nodes_and_update_sp_symbols(self):
        self.det_prs = []
        self.drives_prs = []
        self.gammars_prs = []
        self.sigmas_prs = []
        for i, node in enumerate(self.nodes):
            self.det_prs.append(sp.symbols([str(det)+'^{{({:})}}'.format(i) for det in node.detunings], real=True, positive=True))
            self.drives_prs.append(sp.symbols([str(drive)+'^{{({:})}}'.format(i) for drive in node.drives], real=True, positive=True))
            self.gammars_prs.append(sp.symbols([str(gammar)+'^{{({:})}}'.format(i) for gammar in node.gammas_r], real=True, positive=True))
            self.sigmas_prs.append({key+'^{:}'.format(i): sp.symbols(str(sigma) +'^{{({:})}}'.format(i)) for (key,sigma) in node.sigmas.items()})

    def update_sp_variable_in_SLH_of_nodes(self):
        for i, node in enumerate(self.nodes):
            S = node.S.subs({det: det_pr for det, det_pr in zip(node.detunings, self.det_prs[i])}).\
                          subs({drive: drive_pr for drive, drive_pr in zip(node.drives, self.drives_prs[i])}).\
                             subs({gamma_r: gammar_pr for gamma_r, gammar_pr in zip(node.gammas_r, self.gammars_prs[i])}).\
                                subs({sigma: sigma_pr for sigma, sigma_pr in zip(node.sigmas.values(), self.sigmas_prs[i].values())})
            L = node.L.subs({det: det_pr for det, det_pr in zip(node.detunings, self.det_prs[i])}).\
                          subs({drive: drive_pr for drive, drive_pr in zip(node.drives, self.drives_prs[i])}).\
                            subs({gamma_r: gammar_pr for gamma_r, gammar_pr in zip(node.gammas_r, self.gammars_prs[i])}). \
                              subs({sigma: sigma_pr for sigma, sigma_pr in zip(node.sigmas.values(), self.sigmas_prs[i].values())})
            H = node.H.subs({det: det_pr for det, det_pr in zip(node.detunings, self.det_prs[i])}).\
                          subs({drive: drive_pr for drive, drive_pr in zip(node.drives, self.drives_prs[i])}). \
                                subs({gamma_r: gammar_pr for gamma_r, gammar_pr in zip(node.gammas_r, self.gammars_prs[i])}). \
                                    subs({sigma: sigma_pr for sigma, sigma_pr in zip(node.sigmas.values(), self.sigmas_prs[i].values())})
            node.updated_SLH = (S, L, H)
            node.H_rot_rwa = node.updated_SLH[2]
        return True


    def construct_hamiltonian(self, nodes = 'All'):
        '''
        Dare you fucking idiot using this function until you have all the nodes being added with its
        hamiltonians !!11!!!

        First, this function is constructs the hamiltonian in RWA but does not take the interaction part
        (neither waveguide interaction, nor direct interaction)
        '''
        if nodes != 'All':
            nodes_for_ham = nodes
        else:
            nodes_for_ham = self.nodes

        H_nodes = []
        for i, node in enumerate(nodes_for_ham):
            H_nodes.append(node.H_rot_rwa.subs({det: det_pr for det, det_pr in zip(node.detunings, self.det_prs[i])}).\
                          subs({drive: drive_pr for drive, drive_pr in zip(node.drives, self.drives_prs[i])}))

        self.Hnodes = sp.kronecker_product(*H_nodes)

        return self.Hnodes

    def set_all_the_gammasr_equal(self, gamma):
        [node.set_gammasr((node.dim-1)*[gamma]) for node in self.nodes]

    def series_rule(self, node1, node2):
        '''

        :param node1:
        :param node2:
        :return:

        Constructs new SLH triple for cascaded in series connection of two nodes.
        '''
        SLH1 = node1.updated_SLH
        SLH2 = node2.updated_SLH

        d1 = node1.dim
        I1 = sp.eye(d1)
        d2 = node2.dim
        I2 = sp.eye(d2)

        [S1, S2] = [SLH1[0], SLH2[0]]
        [L1, L2] = [SLH1[1], SLH2[1]]
        [H1, H2] = [SLH1[2], SLH2[2]]

        L1d = L1.T.conjugate()
        L2d = L2.T.conjugate()
        S2d = S2.conjugate()
        R1 = S2*S1
        R2 = L2 + S1*L1
        Hint = -sp.I*(L2d*S2d*L1 - L1d*S2*L2)/2
        ser_SLH = (R1, R2, Hint)#+self.construct_hamiltonian([node1,node2])
        return ser_SLH

    def concatenation_rule(self, node1, node2):
        SLH1 = node1.updated_SLH
        SLH2 = node2.updated_SLH

        d1 = node1.dim
        I1 = sp.eye(d1)
        d2 = node2.dim
        I2 = sp.eye(d2)

        R1 = sp.kronecker_product(SLH1[0], SLH2[0])

        L1 = sp.BlockMatrix([[sp.kronecker_product(L, I2)] for L in SLH1[1].blocks])
        L2 = sp.BlockMatrix([[sp.kronecker_product(I1, L)] for L in SLH2[1].blocks])

        R2 = sp.BlockMatrix([[sp.block_collapse(L1)]])#,[sp.block_collapse(L2)]])
        R3 = sp.kronecker_product(node1.H_rot_rwa,node2.H_rot_rwa)
        concat_SLH = (R1,R2,R3)
        return concat_SLH


    def apply_series_rule(self, which_nodes='All'):
        '''
        The function takes (S,L,H) triple for the list of selected nodes (for all the nodes, by default) and apply the
        rule of series connection between nodes () --> () --> () and so on.

        This function is not working currently for more that 2 nodes.
        '''

        self.network_SLH = None
        if which_nodes == 'All':
            nodes = self.nodes
        else:
            nodes = which_nodes
        self.casc_SLH = None

        for i, node in enumerate(nodes[:-1]):

            next_node = nodes[i+1]
            if i == 0:
                self.network_SLH = self.series_rule(node, next_node)
                self.current_nodes = deepcopy(node)
                self.current_nodes.updated_SLH = self.network_SLH
                self.current_nodes.H_rot_rwa = self.current_nodes.updated_SLH[2]

            if i >= 1:
                pad_el = Node(str(2**i)+'pad')

                self.next_node_for_pad = deepcopy(next_node)
                self.next_node_for_pad.updated_SLH = self.concatenation_rule(next_node, pad_el)
                self.network_SLH = self.series_rule(self.current_nodes, self.next_node_for_pad)
                self.current_nodes.updated_SLH = self.network_SLH
                self.current_nodes.H_rot_rwa = self.current_nodes.updated_SLH[2]

        self.casc_SLH = self.network_SLH

        return self.casc_SLH

    def apply_series_rule_correctly(self, which_nodes='All'):
        pass
        # self.node_copies = []
        # if which_nodes == 'All':
        #     nodes = self.nodes
        # else:
        #     nodes = which_nodes
        # self.casc_SLH = None
        # n_nodes = len(nodes)
        # dim_ext = Node('2pad')
        #
        # S_list = [sp.eye(2)]
        # L_list = [sp.eye(2)]
        # H_list = []
        #
        # for i, node in enumerate(nodes):
        #     self.node_copies.append(deepcopy(node))
        #     new_S = sp.kronecker_product(*)




    def construct_interaction_hamiltonian(self):
        # for i in self.N:
        #     for j in self.N:
        pass
