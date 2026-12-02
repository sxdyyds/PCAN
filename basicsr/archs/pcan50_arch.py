import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import ops
from einops import rearrange
from basicsr.utils.registry import ARCH_REGISTRY

class CSA(nn.Module):
    def __init__(self, dim):
        '''
        Cross-Symmetric Aggregation Module
        '''
        super(CSA, self).__init__()

        self.hidden_dim = dim // 2

        self.conv_0 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.conv_1 = nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=3 // 2, groups=self.hidden_dim)
        self.conv_2 = nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=3 // 2, groups=self.hidden_dim)
        self.act = nn.GELU()
        self.conv_3 = nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=3 // 2, groups=self.hidden_dim)
        self.conv_4 = nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=3 // 2, groups=self.hidden_dim)
        self.proj_out = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x):
        x = self.act(self.conv_0(x))
        x1, x2 = torch.split(x, [self.hidden_dim, self.hidden_dim], dim=1)
        x1 = self.conv_1(x1)
        x2 = self.conv_2(x2)
        x = torch.cat([self.conv_3(x1 * self.act(x2)), self.conv_4(x2 * self.act(x1))], dim=1)

        return self.proj_out(x)

class PDFN(nn.Module):
    def __init__(self, dim, growth_rate=2.0):
        '''
        Partial DWConv-based feedforward network
        '''
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        p_dim = int(hidden_dim * 0.5)
        self.conv_0 = nn.Conv2d(dim, hidden_dim, 1, 1, 0)

        # self.conv_1 = nn.Conv2d(p_dim, p_dim, 3, padding=3//2, groups=p_dim)
        kernel_size = 15
        self.dwconv1xk = nn.Conv2d(p_dim, p_dim, kernel_size=(kernel_size, 1),
                                   stride=1,
                                   padding=(kernel_size // 2, 0), groups=p_dim)
        self.dwconvkx1 = nn.Conv2d(p_dim, p_dim, kernel_size=(1, kernel_size),
                                   stride=1,
                                   padding=(0, kernel_size // 2), groups=p_dim)

        self.act = nn.GELU()
        self.conv_2 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)

        self.p_dim = p_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        x = self.act(self.conv_0(x))
        x1, x2 = torch.split(x, [self.p_dim, self.hidden_dim - self.p_dim], dim=1)
        # x1 = self.act(self.conv_1(x1))
        x1 = self.act(self.dwconvkx1(self.dwconv1xk(x1)))
        x = self.conv_2(torch.cat([x1, x2], dim=1))
        return x

class PMCA(nn.Module):
    def __init__(self, dim=16, growth_rate=2.0, num_head=4):
        super(PMCA, self).__init__()
        '''
        Partial multi-head cross attention 
        '''
        hidden = int(growth_rate * dim)

        self.head = num_head

        self.to_q = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, 1, 0),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        )

        self.to_kv = nn.Sequential(
            nn.Conv2d(dim, hidden*2, 1, 1, 0),
            nn.Conv2d(hidden*2, hidden*2, 3, 1, 1, groups=hidden*2)
        )

        self.proj_out = nn.Conv2d(hidden, dim, 1, 1, 0)

        self.alpha = nn.Parameter(torch.zeros(1, 1, hidden // (num_head*2), hidden // num_head), requires_grad=True)

    def forward(self, x):
        b, c, h, w = x.shape

        q1, q2 = self.to_q(x).chunk(2, dim=1)
        k, v = self.to_kv(x).chunk(2, dim=1)

        q1 = rearrange(q1, 'b (d c) h w -> b d c (h w)', d=self.head)
        k = rearrange(k, 'b (d c) h w -> b d (h w) c', d=self.head)
        v = rearrange(v, 'b (d c) h w -> b d c (h w)', d=self.head)

        q1 = F.normalize(q1, dim=-1)
        k  = F.normalize(k, dim=-2)

        out = F.softmax((q1 @ k) + 1e-7, dim = -1) @ v
        out = rearrange(out, 'b d c (h w) -> b (d c) h w', d=self.head, h=h, w=w)

        return self.proj_out(torch.cat([out, q2], dim = 1))

class PCTB(nn.Module):
    def __init__(self, dim, ffn_scale=2):
        super().__init__()

        self.csa = CSA(dim)
        self.pmca = PMCA(dim, ffn_scale)
        self.pdfn = PDFN(dim, ffn_scale)

    def forward(self, x):
        x = self.csa(F.normalize(x)) + x
        x = self.pmca(F.normalize(x)) + x
        x = self.pdfn(F.normalize(x)) + x
        return x

@ARCH_REGISTRY.register()
class PCAN50(nn.Module):
    def __init__(self, dim=36, n_blocks=8, ffn_scale=2, upscaling_factor=4):
        super().__init__()
        self.scale = upscaling_factor

        self.to_feat = nn.Conv2d(3, dim, 3, 1, 1)

        self.feats = nn.Sequential(*[PCTB(dim, ffn_scale) for _ in range(n_blocks)])

        self.to_img = nn.Sequential(
            nn.Conv2d(dim, 3 * upscaling_factor ** 2, 3, 1, 1),
            nn.PixelShuffle(upscaling_factor)
        )

    def forward(self, x):
        x = self.to_feat(x)
        x = self.feats(x) + x
        x = self.to_img(x)
        return x


if __name__ == '__main__':

    from thop import profile
    from thop import clever_format

    upscale = 4
    height = (1280 // upscale)
    width = (720 // upscale)

    model = PCAN50(dim=36, n_blocks=8, ffn_scale=2, upscaling_factor=upscale)
    input = torch.randn(1, 3, height, width)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    input = input.to(device)
    macs, params = profile(model.to(device), inputs=(input,))
    macs, params = clever_format([macs, params], "%.3f")
    print("macs:", macs)
    print("params:", params)