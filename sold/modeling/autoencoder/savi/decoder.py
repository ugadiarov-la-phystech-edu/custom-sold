from sold.modeling.autoencoder.cnn.encoder import CnnEncoder
from sold.modeling.autoencoder.savi.encoder import ImagePositionalEmbedding
import torch
import torch.nn.functional as F


class SaviCnnDecoder(CnnEncoder):
    """CNN Decoder proposed by Slot Attention (https://arxiv.org/pdf/2006.15055, Section E.3)."""

    def __init__(
        self,
        image_size: tuple[int, int],
        num_channels: list[int],
        kernel_sizes: list[int],
        strides: list[int],
        in_channels: int,
    ) -> None:
        super().__init__(
            num_channels + [4],
            kernel_sizes
            + [
                3,
            ],
            strides
            + [
                1,
            ],
            in_channels,
        )  # Add final convolutional layer projecting to RGB + mask.
        self.image_size = tuple(image_size)  # Not an OmegaConf list, which torch.compile cannot trace.
        self.slot_dim = in_channels
        self.positional_embedding = ImagePositionalEmbedding(feature_dim=in_channels, image_size=image_size)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self.image_size = tuple(self.image_size)  # Checkpoints pickled before this kept the OmegaConf list.

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_slots, slot_dim = slots.size()
        if slot_dim != self.slot_dim:
            raise ValueError(f"Expected slot dimension to be {self.slot_dim}, but got {slot_dim}")

        decoded = self.encoder[1:](self._first_layer(slots.reshape(-1, slot_dim, 1, 1)))
        decoded = decoded.reshape(batch_size, -1, 4, *self.image_size)  # Shape: (B, num_slots, 4, H, W).
        rgbs, mask_logits = decoded.split([3, 1], dim=2)
        masks = F.softmax(mask_logits, dim=1)
        return torch.clamp(rgbs, 0, 1), masks

    def _first_layer(self, slots: torch.Tensor) -> torch.Tensor:
        """The first layer's convolution(slots + positions), for slots (B * num_slots, slot_dim, 1, 1) broadcast over
        the image. The convolution is linear, so the positions are convolved once, as one image, and each slot as a
        kernel-sized constant image, which already holds every distinct output (the interior value and, with zero
        padding, one per distance to a border); its centre row and column are then repeated out to the image size."""
        convolution = self.encoder[0]
        positions = self.positional_embedding.projection(self.positional_embedding.grid)  # Shape: (1, slot_dim, H, W).
        (height, width), (kernel_height, kernel_width) = self.image_size, convolution.kernel_size
        unit_steps = convolution.stride == (1, 1) and convolution.dilation == (1, 1)
        if not unit_steps or height < kernel_height or width < kernel_width:
            return convolution(slots + positions)

        # A layer that keeps the image size pads kernel - 1 zeros, (kernel - 1) // 2 of them before the image: so do
        # SamePadConv2d, the Conv2d with its own padding in older pickled decoders (odd kernels) and padding="same".
        cases = slots.expand(-1, -1, kernel_height, kernel_width)
        cases = F.conv2d(cases, convolution.weight, padding="same", groups=convolution.groups)  # The bias comes below.
        top, left = (kernel_height - 1) // 2, (kernel_width - 1) // 2
        above, row, below = cases.split([top, 1, kernel_height - top - 1], dim=2)
        cases = torch.cat([above, row.expand(-1, -1, height - kernel_height + 1, -1), below], dim=2)
        before, column, after = cases.split([left, 1, kernel_width - left - 1], dim=3)
        cases = torch.cat([before, column.expand(-1, -1, -1, width - kernel_width + 1), after], dim=3)
        return cases + convolution(positions)  # Shape: (B * num_slots, num_channels, H, W).
