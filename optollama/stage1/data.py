"""Fixed splits, token rasterization and shared optical conditions."""

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open

from optollama.data.dataset import collect_safetensor_paths
from optollama.data.depth_field import build_depth_field_vocab, depth_bins_for, depth_field_material_token_ids, depth_field_runs
from optollama.data.token import init_tokens, layer_token_parts
from optollama.evaluation.simulation import TMMContext, material_runs_to_token_tensors, simulate_token_sequence
from optollama.model.depth_field_diffusion import DepthFieldModelConfig


class Grid:
    """Bind the physical vocabulary to a fixed depth and wavelength grid."""

    def __init__(self, cfg):
        self.cfg = cfg
        tokens, ids, self.names, *_, eos, pad, msk = init_tokens(cfg["TOKENS_PATH"])
        self.special = dict(eos=eos, pad=pad, msk=msk)
        self.vocab = build_depth_field_vocab(tokens, ids)
        self.dz = cfg["DEPTH_FIELD"]["DZ_NM"]
        self.bins = depth_bins_for(cfg["DEPTH_FIELD"]["MAX_THICKNESS_NM"], self.dz)
        self.wl = torch.arange(cfg["WAVELENGTH_MIN"], cfg["WAVELENGTH_MAX"] + 1, cfg["WAVELENGTH_STEPS"])
        self.model_config = DepthFieldModelConfig(
            spectrum_shape=(3, len(self.wl)),
            depth_bins=self.bins,
            num_materials=self.vocab.num_clean_classes,
            **cfg["DEPTH_FIELD"]["MODEL"],
        )
        self.widths = torch.zeros(len(tokens), dtype=torch.long)
        self.labels = torch.full_like(self.widths, self.vocab.void_id)
        for i, token in enumerate(tokens):
            parts = layer_token_parts(token)
            if parts:
                name, nm = parts
                if nm <= 0 or nm % self.dz:
                    raise ValueError(f"{token} does not fit the grid")
                self.widths[i] = int(nm / self.dz)
                self.labels[i] = self.vocab.material_to_id[name]
        self.contexts = {}
        self.manifest = {"tokens": hashlib.sha256(Path(cfg["TOKENS_PATH"]).read_bytes()).hexdigest()}
        self.manifest["materials"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(cfg["MATERIALS_PATH"]).glob("*.csv"))
        }

    def raster(self, stacks):
        """Vectorized equivalent of rasterize_stack_to_depth_field for on-grid layers."""
        if (stacks < 0).any() or (stacks >= len(self.names)).any():
            raise ValueError("Invalid token ID")
        active = (stacks == self.special["eos"]).cumsum(1) == 0
        ends = (self.widths[stacks] * active).cumsum(1)
        if (ends[:, -1] > self.bins).any():
            raise ValueError("Stack exceeds depth range, refusing to clip")
        positions = torch.arange(self.bins).expand(len(stacks), -1).contiguous()
        layer = torch.searchsorted(ends, positions, right=True)
        return torch.nn.functional.pad(self.labels[stacks], (0, 1), value=self.vocab.void_id).gather(1, layer)

    def decode(self, field):
        """Keep exact run lengths, including runs beyond the token thickness range."""
        if ((field < 0) | (field >= self.vocab.num_clean_classes)).any():
            raise ValueError("Invalid clean class")
        return depth_field_runs(field, self.vocab, dz_nm=self.dz)

    def simulate(self, designs, device="cpu"):
        """Use the repository's normal-incidence s-polarized coherent TMM."""
        if device not in self.contexts:
            self.contexts[device] = TMMContext.make(
                dict(INCIDENCE_ANGLE=0.0, WAVELENGTHS=self.wl, MATERIALS_PATH=self.cfg["MATERIALS_PATH"]), self.names, device
            )
        # Pack runs on the host. A fragmented field can have 2,000 layers,
        # making a separate CUDA scalar write per token and width costly.
        ids, widths = material_runs_to_token_tensors(
            designs,
            material_to_token_id=depth_field_material_token_ids(self.vocab),
            device="cpu",
            pad=self.special["pad"],
            eos=self.special["eos"],
        )
        return simulate_token_sequence(
            ids.to(device), self.contexts[device], thickness_override=widths.to(device), **self.special
        ).cpu()

    def subset(self, split, n, offset=0):
        """Preload deterministic prefixes as compact tensors without full-shard reads."""
        if n < 1 or offset < 0:
            raise ValueError("Invalid subset")
        if self.cfg["DATA_LOADING"]["TOY"]:
            ids = [self.vocab.material_to_id[m] for m in ("SiO2", "Ag")]
            fields = torch.tensor(ids)[:, None].expand(2, self.bins)
            spectra = self.simulate([self.decode(row) for row in fields])
            index = torch.arange(offset, offset + n) % 2
            return spectra[index], fields[index]
        if self.wl.tolist() != list(range(300, 1701, 5)):
            raise ValueError("Expected the realistic 300..1700 nm grid")
        paths = collect_safetensor_paths(self.cfg["PATHS"][split])
        spectra = torch.empty(n, 3, len(self.wl), dtype=torch.float16)
        fields = torch.empty(n, self.bins, dtype=torch.uint8)
        if self.vocab.num_clean_classes > 256:
            raise ValueError("Compact cache supports up to 256 classes")
        used = 0
        source = self.manifest[split] = []
        for path in paths:
            with safe_open(path, framework="pt") as f:
                x, y = f.get_slice("spectra"), f.get_slice("thin_films")
                count = x.get_shape()[0]
                if offset >= count:
                    offset -= count
                    continue
                take = min(n - used, count - offset)
                digest = hashlib.sha256()
                for start in range(0, take, 2048):
                    end = min(start + 2048, take)
                    raw = slice(offset + start, offset + end)
                    dest = slice(used + start, used + end)
                    spec, stack = x[raw], y[raw]
                    if not torch.isfinite(spec).all() or spec.shape[1:] != (3, len(self.wl)):
                        raise ValueError(f"Bad spectra in {path}")
                    digest.update(spec.numpy().tobytes())
                    digest.update(stack.numpy().tobytes())
                    spectra[dest] = spec
                    fields[dest] = self.raster(stack.long())
                source.append([path, offset, take, digest.hexdigest()])
                used += take
                offset = 0
                if used == n:
                    return spectra, fields
        raise ValueError(f"Only {used} rows available for {split}, need {n}")
