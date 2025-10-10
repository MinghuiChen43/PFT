import torch

from math import factorial
from gpytorch.kernels import Kernel

from loguru import logger
from copy import deepcopy

cdist = Kernel().covar_dist


def flatten(lst):
    tmp = [i.contiguous().view(-1, 1) for i in lst]
    return torch.cat(tmp).view(-1)


def simplex_parameters(module, params, num_vertices):
    for name in list(module._parameters.keys()):
        if module._parameters[name] is None:
            continue

        data = module._parameters[name].data

        module._parameters.pop(name)

        for i in range(num_vertices):
            module.register_parameter(
                name + "_vertex_" + str(i),
                torch.nn.Parameter(data.clone().detach_().requires_grad_()),
            )
        params.append((module, name))


def unsimplex_parameters(module, num_vertices, used_imp=False):
    name_list = []

    for name in list(module._parameters.keys()):
        if module._parameters[name] is None:
            continue

        if "_vertex_" in name:
            head, sep, tail = name.partition("_vertex_")
            if head not in name_list:
                name_list.append(head)

    for name in name_list:
        data = 0.0
        for i in range(num_vertices):
            data += (module.__getattr__(name + "_vertex_" + str(i))) / num_vertices
            module._parameters.pop(name + "_vertex_" + str(i))

        module._parameters.pop(name + "_init")
        if used_imp:
            module._parameters.pop(name + "_imp")

        module._parameters[name] = data.clone().detach_().requires_grad_()



class BasicSimplex(torch.nn.Module):
    def __init__(
        self,
        base_vertex,
        num_vertices=1,
        fixed_points=[False],
        no_simplex_head=False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.no_simplex_head = no_simplex_head

        self.params = list()

        self.base_vertex = base_vertex
        if self.no_simplex_head:
            self.base_vertex.base.apply(
                lambda module: simplex_parameters(
                    module=module,
                    params=self.params,
                    num_vertices=num_vertices,
                )
            )
        else:
            self.base_vertex.apply(
                lambda module: simplex_parameters(
                    module=module,
                    params=self.params,
                    num_vertices=num_vertices,
                )
            )
        self.num_vertices = num_vertices
        self._fix_points(fixed_points)
        self.n_vert = num_vertices

        self._add_init_vertex()

        self.used_imp = False

    def _fix_points(self, fixed_points):
        for module, name in self.params:
            for vertex in range(self.num_vertices):
                if fixed_points[vertex]:
                    module.__getattr__(name + "_vertex_" + str(vertex)).detach_()

    def sample(self, coeffs_t):
        for module, name in self.params:
            new_par = 0.0
            for vertex in range(self.num_vertices):
                vert = module.__getattr__(name + "_vertex_" + str(vertex))
                new_par = new_par + vert * coeffs_t[vertex]

            module.__setattr__(name, new_par)

    # cmh: spike distribution
    def vertex_weights(self):
        # spike_coeff = 2
        # coeff_list = np.random.dirichlet(
        #     np.ones(self.num_vertices) * spike_coeff, size=1
        # )
        # return torch.from_numpy(coeff_list).float().requires_grad_().cuda()
        exps = -torch.rand(self.num_vertices).log()
        return exps / exps.sum()

    def forward(self, X, coeffs_t=None):
        if coeffs_t is None:
            coeffs_t = self.vertex_weights()

        self.sample(coeffs_t)
        return self.base_vertex(X)

    def _add_init_vertex(self):
        for module, name in self.params:
            module.register_parameter(
                name + "_init",
                torch.nn.Parameter(
                    module.__getattr__(name + "_vertex_0").data.clone().detach_()
                ),
            )
            module.__getattr__(name + "_init").detach_()

    def add_vertex(self, given_model=None):
        new_vertex = self.num_vertices

        if given_model is not None:
            new_params = list()
            given_model_copy = deepcopy(given_model)
            given_model_copy.apply(
                (
                    lambda module: simplex_parameters(
                        module=module,
                        params=new_params,
                        num_vertices=1,
                    )
                )
            )
            child_modules = iter(new_params)

        # for module, name in self.params:
        #     logger.info(f"Inner module name: {type(module)}")
        #     logger.info(f"Name: {name}")

        for module, name in self.params:
            data = 0.0
            if given_model is None:
                for vertex in range(self.num_vertices):
                    with torch.no_grad():
                        data += module.__getattr__(name + "_vertex_" + str(vertex))
                if self.num_vertices == 0:
                    data = module.__getattr__(name)
                else:
                    data = data / self.num_vertices
            else:
                vertex = 0
                new_module = next(child_modules)[0]
                # logger.info(f"New module name: {type(new_module)}")
                # logger.info(f"Inner module name: {type(module)}")
                data += new_module._parameters[name + "_vertex_" + str(vertex)].data

            module.register_parameter(
                name + "_vertex_" + str(new_vertex),
                torch.nn.Parameter(data.clone().detach_().requires_grad_()),
            )
        self.num_vertices += 1

    def total_volume(self):
        n_vert = self.num_vertices

        dist_mat = 0.0

        if self.used_imp:
            for module, name in self.params:
                all_vertices = []  # * self.num_vertices
                for vertex in range(self.num_vertices):
                    par = module.__getattr__(name + "_vertex_" + str(vertex))
                    imp_par = module.__getattr__(name + "_imp")
                    all_vertices.append(flatten(par).mul(flatten(imp_par)))
                par_vecs = torch.stack(all_vertices)
                dist_mat = dist_mat + cdist(par_vecs, par_vecs).pow(2)
        else:
            for module, name in self.params:
                all_vertices = []  # * self.num_vertices
                for vertex in range(self.num_vertices):
                    par = module.__getattr__(name + "_vertex_" + str(vertex))
                    all_vertices.append(flatten(par))
                par_vecs = torch.stack(all_vertices)
                dist_mat = dist_mat + cdist(par_vecs, par_vecs).pow(2)

        mat = torch.ones(n_vert + 1, n_vert + 1) - torch.eye(n_vert + 1)
        # dist_mat = cdist(par_vecs, par_vecs).pow(2)
        mat[:n_vert, :n_vert] = dist_mat

        norm = (factorial(n_vert - 1) ** 2) * (2.0 ** (n_vert - 1))
        return torch.abs(torch.det(mat)).div(norm)

    def dist_from_init(self):
        dist = 0.0
        if self.used_imp:
            for module, name in self.params:
                par = module.__getattr__(name + "_vertex_" + str(self.num_vertices - 1))
                init_par = module.__getattr__(name + "_init")
                imp_par = module.__getattr__(name + "_imp")
                par_vecs = flatten(par)
                init_par_vecs = flatten(init_par)
                imp_vecs = flatten(imp_par)
                dist += (par_vecs - init_par_vecs).mul(imp_vecs).pow(2).sum()
        else:
            for module, name in self.params:
                par = module.__getattr__(name + "_vertex_" + str(self.num_vertices - 1))
                init_par = module.__getattr__(name + "_init")
                par_vecs = flatten(par)
                init_par_vecs = flatten(init_par)
                dist += (par_vecs - init_par_vecs).pow(2).sum()
        return dist

    def par_vectors(self):
        all_vertices_list = []
        for vertex in range(self.num_vertices):
            vertex_list = []
            for module, name in self.params:
                val = module.__getattr__(name + "_vertex_" + str(vertex)).detach()
                vertex_list.append(val)
            all_vertices_list.append(flatten(vertex_list))
        return torch.stack(all_vertices_list)

    def weight_averaging(self):
        for module, name in self.params:
            data = 0.0
            for vertex in range(self.num_vertices):
                data += (
                    module.__getattr__(name + "_vertex_" + str(vertex)).clone().detach()
                )
            data /= self.num_vertices
            module.register_parameter(
                name + "_avg",
                torch.nn.Parameter(data.clone().detach_().requires_grad_()),
            )

    def unsimplex(self):
        self.base_vertex.apply(
            lambda module: unsimplex_parameters(
                module=module, num_vertices=self.num_vertices
            )
        )
        self.num_vertices = 0


        #     state_dict[str(module) + "." + str(name)] = (
        #         data.clone().detach_().requires_grad_()
        #     )
        # return state_dict

    def add_weight_importance(self, grad_net):
        self.used_imp = True
        imp_list = list()
        grad_net.apply(
            lambda module: simplex_parameters(
                module=module,
                params=imp_list,
                num_vertices=1,
            )
        )

        for (module, name), (imp_module, imp_name) in zip(self.params, imp_list):
            imp_data = imp_module.__getattr__(imp_name + "_vertex_0")

            module.register_parameter(
                name + "_imp",
                torch.nn.Parameter(imp_data.clone().detach_()),
            )

    def freeze_base(self):
        for param in self.base_vertex.base.parameters():
            param.requires_grad = False

    def freeze_head(self):
        for param in self.base_vertex.head.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        for name, param in self.base_vertex.base.named_parameters():
            # only last vertex is active
            if "vertex_" + str(self.num_vertices - 1) in name:
                param.requires_grad = True

        for name, param in self.base_vertex.head.named_parameters():
            if self.no_simplex_head:
                param.requires_grad = True
            else:
                # only last vertex is active
                if "vertex_" + str(self.num_vertices - 1) in name:
                    param.requires_grad = True

    def update_vertex(self, given_model, vertex_idx):
        if vertex_idx == -1:
            vertex_idx = self.num_vertices - 1

        iter_param = iter(given_model.named_parameters())
        for name, param in self.base_vertex.named_parameters():
            if "vertex_" + str(vertex_idx) in name:
                new_name, new_param = next(iter_param)
                param.data = new_param.data.clone()
