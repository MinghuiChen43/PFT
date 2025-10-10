"""
    source1(VP): https://github.com/hjbahng/visual_prompting
    source2(AR): https://github.com/savan77/Adversarial-Reprogramming 
"""
import torch
import torch.nn as nn

from transformers import (
    ResNetModel,
    ViTModel,
    ViTForImageClassification,
)


class Coordinator(nn.Module):
    def __init__(self, encoder_backbone, src_dim):
        super(Coordinator, self).__init__()
        self.backbone = encoder_backbone
        act = nn.GELU  # if args.TRAINER.BLACKVIP.ACT == 'gelu' else nn.ReLU
        self.src_dim = src_dim

        z_dim = 768
        if self.backbone == "vit-mae-base":  #! SSL-MAE VIT-B (n param: 86M)
            self.enc_pt = ViTForImageClassification.from_pretrained(
                "facebook/vit-mae-base"
            )
        elif self.backbone == "vit-base":  #! SUP VIT-B
            self.enc_pt = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        elif self.backbone == "dino-resnet-50":  #! SSL-DINO RN50 (n param: 23M)
            self.enc_pt = ResNetModel.from_pretrained("Ramos-Ramos/dino-resnet-50")
            z_dim = 2048
        else:
            raise ValueError("not implemented")

        self.dec = DecoderManual(z_dim, self.src_dim, act=act, arch=self.backbone)

    def forward(self, x):
        with torch.no_grad():
            if self.backbone == "vit-mae-base":
                #! (N, 197, 768) => pick [CLS] => (N, 768)
                out = self.enc_pt(x, output_hidden_states=True)
                z = out.hidden_states[-1][:, 0, :]
            elif self.backbone == "vit-base":
                #! (N, 197, 768) => pick [CLS] => (N, 768)
                out = self.enc_pt(x)
                z = out.last_hidden_state[:, 0, :]
            elif self.backbone == "dino-resnet-50":
                #! (N, 2048, 7, 7) => pool => (N, 2048)
                out_temp = self.enc_pt(x)
                zdim_ = out_temp.last_hidden_state.shape[1]
                out = out_temp.pooler_output.reshape(-1, zdim_)
                z = out
            else:
                raise ValueError

        wrap = self.dec(z)
        return wrap, z


class DecoderManual(nn.Module):
    def __init__(self, i_dim, src_dim, act=nn.GELU, arch="vit-mae-base"):
        super(DecoderManual, self).__init__()
        if i_dim:
            self.shared_feature = 1
        else:
            self.shared_feature = 0
        if self.shared_feature:
            #! start from 7*7*16(784:16) or 7*7*32(1568:800) or 7*7*64(3,136:2368)
            if (src_dim % 49) != 0:
                raise ValueError("map dim must be devided with 7*7")
            self.p_trigger = torch.nn.Parameter(torch.Tensor(1, src_dim - i_dim))
            torch.nn.init.uniform_(self.p_trigger, a=0.0, b=0.1)  # can be tuned
            src_c = src_dim // 49
        else:
            src_c = src_dim

        bias_flag = False
        body_seq = []

        if arch in ["vit-mae-base", "vit-base"]:
            if src_c >= 64:
                g_c = 64
            else:
                g_c = src_c
            body_seq += [
                nn.ConvTranspose2d(src_c, 64, 2, 2, 0, groups=g_c),
                nn.ConvTranspose2d(64, 64, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(64), act()]
            body_seq += [
                nn.ConvTranspose2d(64, 64, 2, 2, 0, groups=64),
                nn.ConvTranspose2d(64, 32, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(32), act()]
            body_seq += [
                nn.ConvTranspose2d(32, 32, 2, 2, 0, groups=32),
                nn.ConvTranspose2d(32, 32, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(32), act()]
            body_seq += [
                nn.ConvTranspose2d(32, 32, 2, 2, 0, groups=32),
                nn.ConvTranspose2d(32, 16, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(16), act()]
            body_seq += [nn.ConvTranspose2d(16, 3, 2, 2, 0, bias=bias_flag)]
        elif arch == "dino-resnet-50":
            body_seq += [
                nn.ConvTranspose2d(src_c, 64, 2, 2, 0, groups=32),
                nn.ConvTranspose2d(64, 64, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(64), act()]
            body_seq += [
                nn.ConvTranspose2d(64, 64, 2, 2, 0, groups=64),
                nn.ConvTranspose2d(64, 32, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(32), act()]
            body_seq += [
                nn.ConvTranspose2d(32, 32, 2, 2, 0, groups=32),
                nn.ConvTranspose2d(32, 32, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(32), act()]
            body_seq += [
                nn.ConvTranspose2d(32, 32, 2, 2, 0, groups=32),
                nn.ConvTranspose2d(32, 16, kernel_size=1, bias=bias_flag),
            ]
            body_seq += [nn.BatchNorm2d(16), act()]
            body_seq += [nn.ConvTranspose2d(16, 3, 2, 2, 0, bias=bias_flag)]
        else:
            raise ValueError("not implemented")
        self.body = nn.Sequential(*body_seq)

    def forward(self, z):
        if self.shared_feature:
            N = z.shape[0]
            D = self.p_trigger.shape[1]
            p_trigger = self.p_trigger.repeat(N, 1)
            z_cube = torch.cat((z, p_trigger), dim=1)
            z_cube = z_cube.reshape(N, -1, 7, 7)
        else:
            return self.body(z)
        return self.body(z_cube)


class EncoderManual(nn.Module):
    def __init__(self, out_dim, act=nn.GELU, gap=False):
        super(EncoderManual, self).__init__()
        bias_flag = False
        body_seq = []
        body_seq += [
            nn.Conv2d(3, 32, 3, 1, 1),
            nn.Conv2d(32, 32, 2, 2, 0, bias=bias_flag),
        ]
        body_seq += [nn.BatchNorm2d(32), act()]
        body_seq += [
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.Conv2d(32, 64, 2, 2, 0, bias=bias_flag),
        ]
        body_seq += [nn.BatchNorm2d(64), act()]
        body_seq += [
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.Conv2d(64, 64, 2, 2, 0, bias=bias_flag),
        ]
        body_seq += [nn.BatchNorm2d(64), act()]
        body_seq += [
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.Conv2d(64, 128, 2, 2, 0, bias=bias_flag),
        ]
        body_seq += [nn.BatchNorm2d(128), act()]
        body_seq += [
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.Conv2d(128, out_dim, 2, 2, 0, bias=bias_flag),
        ]
        body_seq += [nn.BatchNorm2d(out_dim), act()]
        if gap:
            body_seq += [nn.AdaptiveAvgPool2d((1, 1))]
        self.body = nn.Sequential(*body_seq)

    def forward(self, x):
        return self.body(x)


def padding(args):
    return PadPrompter(args)


def reprogramming(args):
    return PROGRAM(args)


def coordinator_init(args):
    return CoordinatorINIT(args)


def coordinator(args):
    return Coordinator(args)


class PrefixTuningModel(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        
        self.base = args.model
        self.prefix_type = args.prefix_type
        self.rand_init_x = args.rand_init_x
        self.src_dim = args.prefix_src_dim

        self.base_model_name = args.model_name
        self.z_dim = 768

        # freezing base model
        for _, param in self.base.named_parameters():
            param.requires_grad = False

        if self.prefix_type == "decoder_only":
            self.prefix = DecoderManual(self.z_dim, self.src_dim)
        else:
            raise ValueError("not implemented")

        self.num_classes = args.num_classes
        self.p_eps = args.p_eps

        self.classifier = nn.Linear(self.z_dim, self.num_classes)

    def forward(self, x):
        if self.rand_init_x:
            x = x + self.p_eps * torch.randn_like(x)

        if self.prefix_type == "decoder_only":
            if self.base_model_name == "vit-mae-base":
                z = self.base(x, output_hidden_states=True)
                z = z.hidden_states[-1][:, 0, :]

                p_x = x + self.p_eps * self.prefix(z)

                p_z = self.base(p_x, output_hidden_states=True)
                p_z = p_z.hidden_states[-1][:, 0, :]

                return self.classifier(p_z)
            else:
                raise ValueError("not implemented")
        else:
            p_x = x + self.p_eps * self.prefix(x)
            return self.base(p_x)
