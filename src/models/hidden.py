from __future__ import annotations

import torch
from torch import Tensor, nn

from src.noise_layers import Noiser, build_noiser


def _init_module(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class ConvBNRelu(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(channels_out, eps=1e-3),
            nn.ReLU(inplace=True),
        )
        self.apply(_init_module)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class HiddenEncoder(nn.Module):
    def __init__(
        self,
        image_size: int,
        message_length: int,
        encoder_feature_depth: int,
        encoder_pre_message_convolutions: int,
        encoder_post_message_convolutions: int,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.message_length = message_length
        self.image_channels = 3

        pre_message_layers = [ConvBNRelu(self.image_channels, encoder_feature_depth)]
        for _ in range(encoder_pre_message_convolutions):
            pre_message_layers.append(ConvBNRelu(encoder_feature_depth, encoder_feature_depth))
        self.pre_message_conv = nn.Sequential(*pre_message_layers)

        post_message_layers = [ConvBNRelu(encoder_feature_depth + message_length, encoder_feature_depth)]
        for _ in range(encoder_post_message_convolutions):
            post_message_layers.append(ConvBNRelu(encoder_feature_depth, encoder_feature_depth))
        self.post_message_conv = nn.Sequential(*post_message_layers)

        self.final_layer = nn.Conv2d(encoder_feature_depth + self.image_channels, self.image_channels, kernel_size=1)
        _init_module(self.final_layer)

    def forward(self, image: Tensor, message: Tensor) -> Tensor:
        expanded_message = message.unsqueeze(-1).unsqueeze(-1)
        expanded_message = expanded_message.expand(-1, -1, self.image_size, self.image_size)
        encoded_features = self.pre_message_conv(image)
        encoded_features = torch.cat([encoded_features, expanded_message], dim=1)
        encoded_features = self.post_message_conv(encoded_features)
        encoded_features = torch.cat([encoded_features, image], dim=1)
        return self.final_layer(encoded_features)


class HiddenDecoder(nn.Module):
    def __init__(self, message_length: int, decoder_feature_depth: int, decoder_convolutions: int) -> None:
        super().__init__()
        layers = [ConvBNRelu(3, decoder_feature_depth)]
        for _ in range(decoder_convolutions):
            layers.append(ConvBNRelu(decoder_feature_depth, decoder_feature_depth))
        layers.append(ConvBNRelu(decoder_feature_depth, message_length))
        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))
        self.layers = nn.Sequential(*layers)
        self.linear = nn.Linear(message_length, message_length)

    def forward(self, image: Tensor) -> Tensor:
        decoded = self.layers(image)
        decoded = decoded.squeeze(3).squeeze(2)
        return self.linear(decoded)


class HiddenDiscriminator(nn.Module):
    def __init__(self, adversary_feature_depth: int, adversary_convolutions: int) -> None:
        super().__init__()
        layers = [ConvBNRelu(3, adversary_feature_depth)]
        for _ in range(adversary_convolutions):
            layers.append(ConvBNRelu(adversary_feature_depth, adversary_feature_depth))
        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))
        self.before_linear = nn.Sequential(*layers)
        self.linear = nn.Linear(adversary_feature_depth, 2)

    def forward(self, image: Tensor) -> Tensor:
        logits = self.before_linear(image)
        logits = logits.squeeze(3).squeeze(2)
        return self.linear(logits)


class HiddenModel(nn.Module):
    def __init__(
        self,
        image_size: int,
        message_length: int,
        encoder_feature_depth: int,
        encoder_pre_message_convolutions: int,
        encoder_post_message_convolutions: int,
        decoder_feature_depth: int,
        decoder_convolutions: int,
        adversary_feature_depth: int,
        adversary_convolutions: int,
        noise_config: dict | None = None,
    ) -> None:
        super().__init__()
        self.encoder = HiddenEncoder(
            image_size=image_size,
            message_length=message_length,
            encoder_feature_depth=encoder_feature_depth,
            encoder_pre_message_convolutions=encoder_pre_message_convolutions,
            encoder_post_message_convolutions=encoder_post_message_convolutions,
        )
        self.decoder = HiddenDecoder(
            message_length=message_length,
            decoder_feature_depth=decoder_feature_depth,
            decoder_convolutions=decoder_convolutions,
        )
        self.discriminator = HiddenDiscriminator(
            adversary_feature_depth=adversary_feature_depth,
            adversary_convolutions=adversary_convolutions,
        )
        self.noiser: Noiser = build_noiser(noise_config)

    def forward(self, image: Tensor, message: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded_image = self.encoder(image, message)
        noised_image = self.noiser(encoded_image, image)
        decoded_message = self.decoder(noised_image)
        return encoded_image, noised_image, decoded_message

    @torch.no_grad()
    def decode(self, image: Tensor) -> Tensor:
        return self.decoder(image).round().clamp(0.0, 1.0)

    def discriminate(self, image: Tensor) -> Tensor:
        return self.discriminator(image)
