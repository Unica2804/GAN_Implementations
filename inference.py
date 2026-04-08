import argparse
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid, save_image


class ConditionalBn(nn.Module):
    def __init__(self, num_features: int, num_classes: int):
        super().__init__()
        self.num_features = num_features
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.embed = nn.Embedding(num_classes, num_features * 2)
        self.embed.weight.data[:, :num_features] = 1
        self.embed.weight.data[:, num_features:] = 0

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = self.bn(x)
        gamma, beta = self.embed(y).chunk(2, 1)
        gamma = gamma.view(-1, self.num_features, 1, 1)
        beta = beta.view(-1, self.num_features, 1, 1)
        return gamma * out + beta


class ResBlockUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_classes: int):
        super().__init__()
        self.cbn1 = ConditionalBn(in_channels, num_classes)
        self.cbn2 = ConditionalBn(out_channels, num_classes)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="nearest")
        out = self.cbn1(x_up, y)
        out = F.relu(out)
        out = self.conv1(out)
        out = self.cbn2(out, y)
        out = F.relu(out)
        out = self.conv2(out)
        out += self.shortcut(x)
        return out


class Generator(nn.Module):
    def __init__(self, z_dim: int, num_classes: int, out_channels: int):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Linear(z_dim, 256 * 4 * 4)
        self.block = nn.Sequential(
            ResBlockUp(256, 256, num_classes),
            ResBlockUp(256, 128, num_classes),
            ResBlockUp(128, 64, num_classes),
        )
        self.final = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = self.fc(z)
        out = out.view(-1, 256, 4, 4)
        for block in self.block:
            out = block(out, y)
        return self.final(out)


class ResBlockDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
        )
        self.shortcut_pool = nn.Sequential(
            nn.AvgPool2d(2),
            nn.utils.spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            ),
        )
        self.shortcut_npool = nn.utils.spectral_norm(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if x.size(2) > 1 and x.size(3) > 1:
            out = F.avg_pool2d(out, 2)
            out += self.shortcut_pool(x)
        else:
            out += self.shortcut_npool(x)
        return out


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            ),
        )
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.utils.spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        out += self.shortcut(x)
        return out


class Discriminator(nn.Module):
    def __init__(self, num_classes: int, in_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ResBlockDown(in_channels, 64),
            ResBlockDown(64, 128),
            ResBlockDown(128, 256),
            ResBlockDown(256, 512),
        )
        self.resblock = ResBlock(512, 512)
        self.relu = nn.ReLU(inplace=True)
        self.linear = nn.utils.spectral_norm(nn.Linear(512, 1))
        self.embed = nn.utils.spectral_norm(nn.Embedding(num_classes, 512))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.block(x)
        h = self.resblock(h)
        h = self.relu(h)
        h = torch.sum(h, dim=[2, 3])
        out = self.linear(h)
        proj = torch.sum(self.embed(y) * h, dim=1, keepdim=True)
        return out + proj


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def unwrap_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        if "state_dict" in payload and isinstance(payload["state_dict"], dict):
            return strip_module_prefix(payload["state_dict"])
        if "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
            return strip_module_prefix(payload["model_state_dict"])
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            return strip_module_prefix(payload)
    raise ValueError("Unsupported checkpoint format. Expected a state_dict-like object.")


def infer_model_dims(gen_sd: dict[str, torch.Tensor], dis_sd: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    z_dim = gen_sd["fc.weight"].shape[1]
    out_channels = gen_sd["final.2.weight"].shape[0]

    if "embed.weight" in dis_sd:
        num_classes = dis_sd["embed.weight"].shape[0]
    else:
        num_classes = gen_sd["block.0.cbn1.embed.weight"].shape[0]

    return z_dim, num_classes, out_channels


def infer_discriminator_in_channels(dis_sd: dict[str, torch.Tensor]) -> int:
    for key in ("block.0.block.1.weight_orig", "block.0.block.1.weight"):
        if key in dis_sd:
            return dis_sd[key].shape[1]
    raise KeyError("Could not infer discriminator input channels from checkpoint.")


def infer_image_size(gen_sd: dict[str, torch.Tensor]) -> int:
    block_indices = set()
    for key in gen_sd:
        if key.startswith("block."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                block_indices.add(int(parts[1]))

    if block_indices:
        num_upsamples = max(block_indices) + 1
    else:
        num_upsamples = 3

    return 4 * (2**num_upsamples)


def parse_labels(raw: str | None, num_samples: int, default_class: int = 0) -> list[int]:
    if raw is None or raw.strip() == "":
        return [default_class] * num_samples
    labels = [int(item.strip()) for item in raw.split(",") if item.strip() != ""]
    if len(labels) == 1 and num_samples > 1:
        labels = labels * num_samples
    if len(labels) != num_samples:
        raise ValueError("Number of labels must be 1 or equal to --num-samples")
    return labels


def get_image_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    image_paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        image_paths.extend(path.glob(ext))
    return sorted(image_paths)


def load_and_preprocess_images(paths: Iterable[Path], in_channels: int, image_size: int) -> torch.Tensor:
    mode = "RGB" if in_channels == 3 else "L"
    normalize = transforms.Normalize((0.5,) * in_channels, (0.5,) * in_channels)
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    tensors = []
    for img_path in paths:
        with Image.open(img_path) as img:
            img = img.convert(mode)
            tensors.append(tfm(img))

    if not tensors:
        raise ValueError("No images found for scoring.")
    return torch.stack(tensors, dim=0)


def run_generate(args: argparse.Namespace, generator: Generator, z_dim: int, num_classes: int, device: torch.device) -> None:
    labels = parse_labels(args.labels, args.num_samples, default_class=args.default_class)
    label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    if torch.any((label_tensor < 0) | (label_tensor >= num_classes)):
        raise ValueError(f"Labels must be in [0, {num_classes - 1}]")

    with torch.no_grad():
        z = torch.randn(args.num_samples, z_dim, device=device)
        fake = generator(z, label_tensor).cpu()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.num_samples == 1:
        save_image(fake[0], out_path, normalize=True, value_range=(-1, 1))
    else:
        nrow = args.nrow if args.nrow > 0 else int(args.num_samples**0.5)
        grid = make_grid(fake, nrow=nrow, normalize=True, value_range=(-1, 1))
        save_image(grid, out_path)

    print(f"Saved generated image(s) to: {out_path}")

    if args.save_individual:
        if args.individual_dir:
            individual_dir = Path(args.individual_dir)
        else:
            individual_dir = out_path.parent / f"{out_path.stem}_samples"
        individual_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(fake.size(0)):
            sample_path = individual_dir / f"sample_{idx:03d}.png"
            save_image(fake[idx], sample_path, normalize=True, value_range=(-1, 1))

        print(f"Saved individual {args.image_size}x{args.image_size} samples to: {individual_dir}")


def run_score(args: argparse.Namespace, discriminator: Discriminator, in_channels: int, num_classes: int, device: torch.device) -> None:
    input_path = Path(args.input)
    image_paths = get_image_paths(input_path)
    if not image_paths:
        raise ValueError(f"No images found at: {input_path}")

    labels = parse_labels(args.labels, len(image_paths), default_class=args.default_class)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    if torch.any((label_tensor < 0) | (label_tensor >= num_classes)):
        raise ValueError(f"Labels must be in [0, {num_classes - 1}]")

    images = load_and_preprocess_images(image_paths, in_channels=in_channels, image_size=args.image_size)
    images = images.to(device)
    label_tensor = label_tensor.to(device)

    with torch.no_grad():
        scores = discriminator(images, label_tensor).squeeze(1).cpu()

    print("Projection discriminator scores (higher = more real for the provided class):")
    for p, y, s in zip(image_paths, labels, scores.tolist()):
        print(f"{p}\tlabel={y}\tscore={s:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for cGAN with projection discriminator")
    parser.add_argument("--mode", choices=["generate", "score"], default="generate")
    parser.add_argument("--generator-ckpt", default="checkpoints/ckpt3/checkpoints/cgan_generator.pth")
    parser.add_argument("--discriminator-ckpt", default="checkpoints/ckpt3/checkpoints/cgan_discriminator.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--labels", type=str, default="")
    parser.add_argument("--default-class", type=int, default=0)
    parser.add_argument("--output", type=str, default="generated_images/inference.png")
    parser.add_argument("--nrow", type=int, default=0)
    parser.add_argument("--save-individual", action="store_true")
    parser.add_argument("--individual-dir", type=str, default="")
    parser.add_argument("--image-size", type=int, default=0, help="Override model image size (0 = infer from checkpoint)")

    parser.add_argument("--input", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    gen_payload = torch.load(args.generator_ckpt, map_location="cpu")
    dis_payload = torch.load(args.discriminator_ckpt, map_location="cpu")
    gen_sd = unwrap_state_dict(gen_payload)
    dis_sd = unwrap_state_dict(dis_payload)

    z_dim, num_classes, out_channels = infer_model_dims(gen_sd, dis_sd)
    in_channels = infer_discriminator_in_channels(dis_sd)
    inferred_image_size = infer_image_size(gen_sd)
    if args.image_size <= 0:
        args.image_size = inferred_image_size

    generator = Generator(z_dim=z_dim, num_classes=num_classes, out_channels=out_channels).to(device)
    discriminator = Discriminator(num_classes=num_classes, in_channels=in_channels).to(device)
    generator.load_state_dict(gen_sd)
    discriminator.load_state_dict(dis_sd)
    generator.eval()
    discriminator.eval()

    print(
        f"Loaded checkpoints | z_dim={z_dim} num_classes={num_classes} "
        f"gen_out_channels={out_channels} dis_in_channels={in_channels} image_size={args.image_size}"
    )

    if args.mode == "generate":
        run_generate(args, generator, z_dim, num_classes, device)
    else:
        if not args.input:
            raise ValueError("--input is required when --mode score")
        run_score(args, discriminator, in_channels, num_classes, device)


if __name__ == "__main__":
    main()
