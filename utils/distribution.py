import torch
class GammaInc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a, x)
        return torch.special.gammainc(a, x)

    @staticmethod
    def backward(ctx, grad_output):
        a, x = ctx.saved_tensors
        grad_a = None  # 不支持对 a 的梯度
        # grad_x = grad_output * torch.exp(-x) * torch.pow(x, a - 1) / torch.exp(torch.lgamma(a))
        grad_x = grad_output * torch.exp((a - 1) * torch.log(x) - x - torch.lgamma(a))  # same result as official implement
        return grad_a, grad_x

def gammainc_gradx(a, x):
    return GammaInc.apply(a, x)