import torch


class Force:
    """非线性力元 / Scalar parameters available for continuation."""

    parameters = ()

    def getfrom(self, name):
        return getattr(self, name)

    def setfrom(self, name, var):
        parameter = torch.as_tensor(var, dtype=torch.float64)
        if not parameter.requires_grad:
            parameter = parameter.detach().requires_grad_(True)
        setattr(self, name, parameter)
