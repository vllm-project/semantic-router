"""MOBIUS-1 (30B): ``vllm-sr/mobius-1`` and its FP8 package ``vllm-sr/mobius-1-FP8``.

Entries pin a revision, the SHA-256 of every file the family loads (the
configs, the tokenizer, the chat template, the weight index, every shard, the
readout (and its fingerprint where the release ships one), the vision pack and
the image processor's config, and each served extension package's files) and
the identity (the digest of that file set); references live in
``registry/golden_answers_mobius.json``. The loaded parameters are the text
model's, the vision tower's and the readout's (adapters and heads are not
parameters).
"""

from __future__ import annotations

from .common import ORG, BuiltinModel, with_recorded

MODELS: tuple[BuiltinModel, ...] = (
    BuiltinModel(
        repo_id=f"{ORG}/mobius-1",
        revision="b980e3fab7a418d4b44fd6e27b4bc0f5f8aa57f1",
        family="mobius",
        model_sha256="8e12d367605417b169cba87ae1ce36f107b81bfd8928e887c5c71f262a726424",
        manifest_sha256="",
        loaded_parameters=28_433_492_480,
        backbone="muse_glimmer_text",
        min_device_memory_gib=72,
        files={
            "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
            "config.json": "34b83269c62c35dbad8e9ac8a6b9d38258d37ada868f48b611a5fb38a7d3fa89",
            "decision_config.json": "fb0f87f48149f9e1eb6fd128994c756804e1f76e7f04a39e4206fcb88b9a1da7",
            "extensions/box/adapter.safetensors": "0823808c496803a77a3272d23b46afc7c74a8dd51e428728208d478362daafe1",
            "extensions/box/extension.json": "55aad9ea32bfe683d969340ebdf9f303169fa4cbd144b9ceae87e2ebad4c0522",
            "extensions/box/heads.safetensors": "73c45b2a3429e1305eba4e878317fe7c6002038471561400291f2b24903b7ec9",
            "extensions/extract/adapter.safetensors": "59162fa4cd83602a3ec3e86069f3f7f19b60dc58c052ddcc9a8449b39f927fde",
            "extensions/extract/extension.json": "27917f50434736a7f4ba661dc6d7b7378840b78a9d037bb09611b9ad82c0e21c",
            "extensions/extract/heads.safetensors": "1bd93a323f0090ced428a0291489e94848b1e620c1642e2bf54ea37fbd93f825",
            "extensions/relation/adapter.safetensors": "29f87d97159c37141c3d72471252126e08597a12766963dfdc1cb80bb4e1cf32",
            "extensions/relation/extension.json": "13eed427a493c3988ac0bd870a62f76ce0336db09c510fcef77bba5d796cfd72",
            "extensions/relation/heads.safetensors": "9d9ea52fb233180f943d32184764c67e1dd75c9fa5429118f7b82ed9b4e81dc3",
            "extensions/span/adapter.safetensors": "cef33f63d259f39a0aad905e4750e216b9b78e8d8873de4a861f21931636b791",
            "extensions/span/extension.json": "fda473c13d26deca2e109041afa020e920b94e4ef3fcc9e03a3d9926992d543a",
            "extensions/span/heads.safetensors": "8322eaa05a7e1780f9cb9ae5e6365798d221cf9292997f9e7649f67c23bfca75",
            "extensions/track/adapter.safetensors": "1f75fcd378b6e38dcb0f2264ef77f9ec8718c78a21192a8e0ec8ab47daf32562",
            "extensions/track/extension.json": "48c276ac5165fcaa0fdce7bd575ed83dde237a130572e53b7c39a580bd74419d",
            "extensions/track/heads.safetensors": "6f50ea1c49ba3053d9192c783dcfec061fc56a31b57ce6f1bbe9cee813df7daa",
            "extensions/verify/adapter.safetensors": "d679244cb6822f2b9085cec022512583b316df7fc50e56ab4ba09d799c8cf7d7",
            "extensions/verify/extension.json": "442201475598efd9762b5fe70cc73a4eac40ea1e0fd020c1b8476b4375672b58",
            "extensions/verify/heads.safetensors": "402a6d085301420a3062c1e61fd634f2b0a00dc0917c1ca9e2c17c5e20dfd416",
            "model-00001-of-00013.safetensors": "8817896ebd8a0fce022612cdc664ddb076857b06630bd79f37cc3fb034f3ad7d",
            "model-00002-of-00013.safetensors": "b5e0eb14463be739e4a105a561005c1b4167bf266cab325bccc2276ec68dc740",
            "model-00003-of-00013.safetensors": "cc98b71c2c5dea172af559ae963676b95bcf9c91be01ae04f162d84be79a960a",
            "model-00004-of-00013.safetensors": "76d4f028189dbbf535705653fe6970ed045cb7ad4e278f5dfce908cb43944491",
            "model-00005-of-00013.safetensors": "b358b1764a24cdc7b4e959672948a7342a496551246e2443ba3c0d9f1ac7cccd",
            "model-00006-of-00013.safetensors": "129a1be5d16bcac541408ae33a7e707979a2e10dfbf4fbb2a67ecc54a1c4a9d8",
            "model-00007-of-00013.safetensors": "f8459cc4198bd841ab60dde494fce849b697e970bfb9e4e9418f1271ee2d72cc",
            "model-00008-of-00013.safetensors": "ce64c5fab16027c3b875d0d9e667a0ccab48ab6a2715b90c3e1a97065c27a3d4",
            "model-00009-of-00013.safetensors": "c870ba790da0f6159b88e34199d8bad2a3272704dfb51e6dd149e9c3ecf7a966",
            "model-00010-of-00013.safetensors": "381e5a210783c0ecfcb3209fe12b319fdaa46b634f3f8dec10595a22560296d9",
            "model-00011-of-00013.safetensors": "f1c010b4066f4b54855aaa480d9d2ad8c84176a355501f21695560ddff905900",
            "model-00012-of-00013.safetensors": "0286261e61046de7f39ac8f82cafea1d3773678d89ca7097da7f4a8fcec663dd",
            "model-00013-of-00013.safetensors": "36f3e6c9a6228647023d678d448934c048fdf582cfb9e86aed1d0029023497cb",
            "model.safetensors.index.json": "754765ab0680602da38d17754aab345ff224cafead67649e0c6fa84515e47dea",
            "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
            "readout.safetensors": "6886fe0d9dcf4e61339f379167dd65e0265c1d1875a801f58b1029bfd57b781f",
            "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
            "vision/VISION.json": "4123f221bf7f71aa82a655aed1e86e370a459aecb9fd79357154d0c50de16553",
            "vision/model.safetensors": "671af399974d8ccf9d8c5cc195c161d3e2a2ff50df1258b1cb945a9be9e5773e",
        },
    ),
    BuiltinModel(
        repo_id=f"{ORG}/mobius-1-FP8",
        revision="7d2f66e09c2ecb1a4562cfaf76fba4500aa62705",
        family="mobius",
        model_sha256="e16b915c4f3a01f8be4a62e1fbef862769db93242b1a630ed8918d4fc67cfbd8",
        manifest_sha256="",
        loaded_parameters=28_433_492_480,
        backbone="muse_glimmer_text",
        min_device_memory_gib=48,
        files={
            "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
            "config.json": "26e08e22cc1d722215b930bdb3e6be4f475816c5e7ec1ad04406031589cc9ec7",
            "decision_config.json": "fb0f87f48149f9e1eb6fd128994c756804e1f76e7f04a39e4206fcb88b9a1da7",
            "extensions/box/adapter.safetensors": "0823808c496803a77a3272d23b46afc7c74a8dd51e428728208d478362daafe1",
            "extensions/box/extension.json": "55aad9ea32bfe683d969340ebdf9f303169fa4cbd144b9ceae87e2ebad4c0522",
            "extensions/box/heads.safetensors": "73c45b2a3429e1305eba4e878317fe7c6002038471561400291f2b24903b7ec9",
            "extensions/extract/adapter.safetensors": "59162fa4cd83602a3ec3e86069f3f7f19b60dc58c052ddcc9a8449b39f927fde",
            "extensions/extract/extension.json": "27917f50434736a7f4ba661dc6d7b7378840b78a9d037bb09611b9ad82c0e21c",
            "extensions/extract/heads.safetensors": "1bd93a323f0090ced428a0291489e94848b1e620c1642e2bf54ea37fbd93f825",
            "extensions/relation/adapter.safetensors": "29f87d97159c37141c3d72471252126e08597a12766963dfdc1cb80bb4e1cf32",
            "extensions/relation/extension.json": "13eed427a493c3988ac0bd870a62f76ce0336db09c510fcef77bba5d796cfd72",
            "extensions/relation/heads.safetensors": "9d9ea52fb233180f943d32184764c67e1dd75c9fa5429118f7b82ed9b4e81dc3",
            "extensions/span/adapter.safetensors": "cef33f63d259f39a0aad905e4750e216b9b78e8d8873de4a861f21931636b791",
            "extensions/span/extension.json": "fda473c13d26deca2e109041afa020e920b94e4ef3fcc9e03a3d9926992d543a",
            "extensions/span/heads.safetensors": "8322eaa05a7e1780f9cb9ae5e6365798d221cf9292997f9e7649f67c23bfca75",
            "extensions/track/adapter.safetensors": "1f75fcd378b6e38dcb0f2264ef77f9ec8718c78a21192a8e0ec8ab47daf32562",
            "extensions/track/extension.json": "48c276ac5165fcaa0fdce7bd575ed83dde237a130572e53b7c39a580bd74419d",
            "extensions/track/heads.safetensors": "6f50ea1c49ba3053d9192c783dcfec061fc56a31b57ce6f1bbe9cee813df7daa",
            "extensions/verify/adapter.safetensors": "d679244cb6822f2b9085cec022512583b316df7fc50e56ab4ba09d799c8cf7d7",
            "extensions/verify/extension.json": "442201475598efd9762b5fe70cc73a4eac40ea1e0fd020c1b8476b4375672b58",
            "extensions/verify/heads.safetensors": "402a6d085301420a3062c1e61fd634f2b0a00dc0917c1ca9e2c17c5e20dfd416",
            "model-00001-of-00007.safetensors": "516f4a6c0b0b99e6b8376c725d493c486d3095572dd115278a1b6fa576f8c1be",
            "model-00002-of-00007.safetensors": "e045bfeaeae37d5d0f72f6d06d10009d2d88f6487a5d1b16ac124194ae39dfab",
            "model-00003-of-00007.safetensors": "f0158b9c630c1eb66b64f358cfe6951bbe734293b0db1d59c70f27b7ac04ff83",
            "model-00004-of-00007.safetensors": "19a9e30c28d48e3cb29d0de2cbc94c1b83fdaf6c073ffeb8884b7cb179195f46",
            "model-00005-of-00007.safetensors": "9f232240f5c974968a723384cbd9a3ff37f8a85586ccb632d9355f99a00d9da8",
            "model-00006-of-00007.safetensors": "648f9807fc832d77d85668ca166f66bca166240d64588811de544546b40578b8",
            "model-00007-of-00007.safetensors": "ed6f7de67b99f478124be4c116e39861e77d3da342760fa8083a79263b8d1bf6",
            "model.safetensors.index.json": "1a4df7ff4cb68c6e03ffb8ad5ccb8a8ff5a91b27b04db8c6bf11e0553e0c5eb3",
            "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
            "readout.safetensors": "6886fe0d9dcf4e61339f379167dd65e0265c1d1875a801f58b1029bfd57b781f",
            "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
            "vision/VISION.json": "4123f221bf7f71aa82a655aed1e86e370a459aecb9fd79357154d0c50de16553",
            "vision/model.safetensors": "671af399974d8ccf9d8c5cc195c161d3e2a2ff50df1258b1cb945a9be9e5773e",
        },
    ),
)
MODELS = with_recorded(
    MODELS, "golden_answers_mobius.json", "answers", "golden_answers"
)
