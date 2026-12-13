"""Phase 2b Rust `score-decode` differential tests against Phase 0 golden fixtures and edge cases."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
from flax import nnx

from scorer import _native
from scorer.m2 import m2_decode as m2d
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.m2_decode import (
    assign_voices_structured,
    compute_duration_candidates,
    decode_durations_and_voices_coupled,
    decode_durations_structured,
    decode_onsets_structured,
    decode_pitch_spelling_neural,
    decode_staves_viterbi,
    extract_note_grid_inputs,
    refine_durations_by_voice_lane,
    resolve_negative_lead_effective_grid,
    score_grid_parsimony_with_pass1,
)
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.vocab import (
    DURATION_QUARTERS_VOCAB,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_SPELLING_STEPS,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
    nearest_duration_class,
    nearest_onset_class,
)
from scorer.silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence
from scorer.types import NoteEvent, PedalInterval, QuantizedNote

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures/pipeline_golden"
)

# Pre-migration pure-Python reference outputs recorded on Phase 0 golden fixtures.
PHASE0_PYTHON_REFS: Dict[str, Dict[str, Any]] = {
    "asap_shi05m_clean": {
        "grid_inputs_sha": [
            "f18ba22fe5f6856208d30445ca014d392a1935a40e8dc7e629ff54adb9c30829",
            "3935697ac6c4b30c8fa9b0be99de848ce7c6b333b1266577fbe04f5d40a04751",
            "59c2874e0f0a75f8e4b5369382833887a6a32c9120a96658a6fe26a67c489ee4",
            "2cdf06af022c6205a4ab4e5f4dca082be757655114755ba3445ac7c2e2799e85",
            "1f127b8293e8b78149b540225ad79066a32c68079869f12b306c9f3e4ff86131",
            "4b590515d4f255a3afe02e23246a8a28c840a421f37755365d080263cbeaa572",
        ],
        "onsets_sha": [
            "8a9a1323d508b8d5cc5f41ff87cfb684aea3d64439f4a0a24e19460578871ced",
            "05f5b2cf6d28460e0615b71c7d553b1f17e88318931fce9fdc4a96b41e1eb011",
            "8a74fe58b850e3a4e33091128a04ae8de0f3250e276520d7fd1e43dbb2ef8c00",
        ],
        "beat_modes": "250d7f1ef9db5a65f27e4952b2bfe16606a7bf394db6266ffc9842ffa9d2eb18",
        "neg_lead_beats": [
            -0.3197645834833387,
            0.9412011154741049,
            2.2162976747751237,
            3.5128079837560655,
            4.773773682713509,
            6.114413428902626,
        ],
        "neg_lead_dbs": [0, 2, 4, 6, 8, 10],
        "neg_lead_onsets_sha": "f6932995886e76d8607efa7ac60923525d9111b0527ba30393cdabbb359d23b7",
        "staves_sha": "18ab3ca8b2751a00f62030f730085ccb2ba1c2850bffe8f3db3b34636b45865a",
        "staves_sum": 319,
        "cands_sha": {
            "bar_rem_q": "6a47876a20f17a52fbd1c9c6b5fdb4e8f1f1f51dcfbf8ac7b6d56d364a404cb2",
            "eff_sound_dur_q": "b905122d5c212c9859490bfd7636af92c36ea6a76d9f382c69c9969912008c43",
            "eff_sound_dur_sec": "a37a3d90ec0f08b2423a020b65cddd90e1d0e5573c44aabe326483a784b5ac59",
            "is_grace_out": "05f5b2cf6d28460e0615b71c7d553b1f17e88318931fce9fdc4a96b41e1eb011",
            "ob_key": "b6ad1f2e78b81347a8f71132c95f2bc515686df8f57f3d0ff10ef9a948426063",
            "on_sec": "fd8ba59631f9efbc6099517600e75c619e8870b89917fb8115f1973b34074086",
            "onset_q": "cc5c1ef9eb185d0221980a80dc15cd068c729d20a5fc5ececb4c7744d6b635fb",
            "top_k_classes": "eba867a107e74611c107faba452dfa339513111cc17791194752a296beff1135",
            "top_k_durs": "eff2da18cb04a39aa5a8f09e011aeacb077be60ac6d91c19b335ec568dac37b8",
            "under_pedal": "d89c04a2019074cc92866a45e4aa09015f5d068529d4061fe09df825c8d9719b",
        },
        "cands_r10_sha": {
            "base_scores": "5cc317d88569026ab29a5b42a7be372149da9c6b55f2b3119c974f757ac96618",
            "dur_probs": "4c64b8f9884b2eb3059b304af554be5e26fb9a510e05cf51691c59cc13abf418",
            "raw_dur_probs": "b971f23f108b51d7b27b499385a3416cec8c9eb0cac1c510d70bab864007a95c",
            "top_k_scores": "24017712101e55bc8d20c5d97f899f3f9c1a820a2a7dca45a9f688d49e7f1dc0",
        },
        "uncoupled_dur_sha": [
            "18cba01fdf46c64d1019c87132b80078f17da7373a804d6042c87ad890e9ceef",
            "05f5b2cf6d28460e0615b71c7d553b1f17e88318931fce9fdc4a96b41e1eb011",
            "b4103649c51316d354ddc1a73c5f2060e47c46b885cc007288ed9f84aa0471d6",
        ],
        "refine_pedonly_sha": [
            "99a6d69c21f7c3571c608c34d49e701a3f970aa8a76c71f2c73d2cfc0869f04a",
            "05f5b2cf6d28460e0615b71c7d553b1f17e88318931fce9fdc4a96b41e1eb011",
            "4ba82c0a5a5425f91e61b344160cbbed1b3fb7cc72247c0e5221c4b548f2623a",
            "2b7d39ce5e7c00b1d57924b08ef78e67e327a3c57a3dd921ff575ff6347f6163",
        ],
        "voices_34": "c6f2b83b9ab92e55b54d93d4718d43ad32c41473e1bbc7bcefbcbe548835e240",
        "voices_514": "ec498c1a3d2f0b2b7fa9d6d44a4a091e5528bd45816f93f8aac0fdb64179a3d1",
        "coupled_voices": "42368bd53bb5c6d240a0ae9b9ed05ed39fc5adbbd55431283aa1273c8e005cf2",
        "coupled_dur_sha": [
            "d8ef95a3b44d4d757875b67b29ef4fa41b974f3f6321021e6f27519aa0932398",
            "05f5b2cf6d28460e0615b71c7d553b1f17e88318931fce9fdc4a96b41e1eb011",
            "6e12ac0570f7c9b6cc4091eef1a98685408afe71c5beab212285d0cd754014e4",
        ],
        "spelling_neural": "6380151baf4fbdf29afc622a3e45f83f06b2d8b990a7a37bab852caec4e15c07",
        "spelling_ps13": "6380151baf4fbdf29afc622a3e45f83f06b2d8b990a7a37bab852caec4e15c07",
        "parsimony": [
            1.9311028908337624,
            0.0,
            0.11273209549071618,
            [0.09531521052122116, 0.6697032451629639, 0.23498156666755676],
        ],
    },
    "asap_shi05m_v050": {
        "grid_inputs_sha": [
            "89aeaddd066a7d11425c8410f7d2caafe75351f4b6c1a8559a1d92411ef6917a",
            "7d6129222ec802be0b77745f310708f8f3518f9a2f90972848e75d134c3d43f3",
            "1776c6d9d7c91627cb85d0d849d229841e4d0341f5f375dfa291432053331641",
            "2f9d6025f448f41f71248b1a2438a0ce468b4396a39e171c2352b6c0764238cf",
            "982cf259f2e7ce0be88bf2ac2e713a821c2e07a4ce1f2bca3aeb621e235cd42d",
            "98b45accc49c1ab8131ea9c4d4524fe435c99b4fa4cebec635d3245cb9396569",
        ],
        "onsets_sha": [
            "3e01a9376fc548aea71ede1e11c1f1adf19115fb198c26cd824e81b09e7e76a2",
            "7083a56530eff9efd3d744647ea6b9caba27a76c067cc5802e501532e8ab04e2",
            "ba69a558cec5f640c288f56599be8cc70630e3a9e664140b2c975692eebce142",
        ],
        "beat_modes": "35bce0fcfbf93c01ff787c5889da71e916947f8caa8f724b1ba4c01dd58d15ce",
        "neg_lead_beats": [
            -0.2997938945889471,
            0.9590129511803389,
            2.217819796949625,
            3.515303555130959,
            4.777062022984028,
            6.118000134974718,
        ],
        "neg_lead_dbs": [0, 4, 8, 12, 16, 20],
        "neg_lead_onsets_sha": "f04270601ea94aa22e6ff9a56acc54c223be5b68682f23b9c8cf32370bc6dcd2",
        "staves_sha": "6366412865f92fcf3d9e4155c6561c41c44782aa9253f619f56af632f29a6bf4",
        "staves_sum": 319,
        "cands_sha": {
            "bar_rem_q": "0fe7819a95d00f92f02315dbe584eb05e73669507f7b33080b5f593f99c11593",
            "eff_sound_dur_q": "29ba72ff25662fcaec5ca50e7b4c03de827095e6a8946fbf700df37444c00604",
            "eff_sound_dur_sec": "df2a36fdbf83b1b5549f79b2342db7cef1c5ff3011d17d36fb48520eaf3d2d54",
            "is_grace_out": "7083a56530eff9efd3d744647ea6b9caba27a76c067cc5802e501532e8ab04e2",
            "ob_key": "b9b3c1d94037fa8a93f73db8ae24649b678af52b45c39325789d2500c83b4b5b",
            "on_sec": "cd9abeb4c9860f9a16d0975db3af2626754d54ba7aab8dd602040ac80637ac6b",
            "onset_q": "3e01a9376fc548aea71ede1e11c1f1adf19115fb198c26cd824e81b09e7e76a2",
            "top_k_classes": "aa5efdacae41cb8a33dd9451a23b78827f623fa52248ad96ca7d3cdd77f7fdb3",
            "top_k_durs": "35f67f284a0bf774a480b89f62b8e97ca1dc82429d4d043f5c0979ba627ce631",
            "under_pedal": "551b50489444a0eee034fe64837aaa942d6a3259d5600d0c49c41aa007ced88d",
        },
        "cands_r10_sha": {
            "base_scores": "85e69954c2272dee374ef54554df6ca25bfc949377317f659d4001fdcb925f7e",
            "dur_probs": "8648d53e0014d77ecdf4229448e814746ec1cde067e0c616b317e8778c5dff9c",
            "raw_dur_probs": "c5eebeb811140b64fac61633ca878e96acbf2f22d28279b7667242bf23d389cc",
            "top_k_scores": "76b79741e80209bc62ecb1ee1f4bfb885f41ea015846ae7f2da498ebef07ff82",
        },
        "uncoupled_dur_sha": [
            "8493e9452eb30d982770bc6eaa9a5a92ce38cec005f5e6feacc313f703b056c8",
            "7083a56530eff9efd3d744647ea6b9caba27a76c067cc5802e501532e8ab04e2",
            "ff11ba8d521151ee8628d1569ac1239cecf333c3b7e738bae2a2ad90e628113d",
        ],
        "refine_pedonly_sha": [
            "c77ed1c81b56642b3d3bf84bd238dd9a864d55c4d19320f9e56d0e5c7860d4ad",
            "7083a56530eff9efd3d744647ea6b9caba27a76c067cc5802e501532e8ab04e2",
            "703f97a8f7960c693c120c527dd60529604b3a2bf5484dbe6f174e8181742e59",
            "54e3ea5534a9c802f6e8c7c1cc2c06fece125d5338830c1a52b6e809e06d978c",
        ],
        "voices_34": "72442916a2cb1caae6ea90cb2d9cd5468f368077a7fa154d49cf6c8b2c12a82d",
        "voices_514": "39c6b7b0117714f5389a54c6241eeb2e79c9a71079d32aea0687e1ffa8ae5786",
        "coupled_voices": "e06befa07287f7a2ad0030b5f4bd54cd4d2adcccaf5ee30c6efc8647f6025146",
        "coupled_dur_sha": [
            "b5f4c14912e2f0a297a42d3a3d6b1d4187c51d4c2dd4c4f91bcb27c252b1a0ea",
            "7083a56530eff9efd3d744647ea6b9caba27a76c067cc5802e501532e8ab04e2",
            "28e3e27f6ba78448edae8e8f934412a6f51559172a03c5e90d1ca928556f5404",
        ],
        "spelling_neural": "bf5ed7992fb07cad200d80704c49a89eb42bbfd79cb4267f92af4c69d873deea",
        "spelling_ps13": "bf5ed7992fb07cad200d80704c49a89eb42bbfd79cb4267f92af4c69d873deea",
        "parsimony": [
            1.8569291979492566,
            0.11155378486055777,
            0.549800796812749,
            [0.27696773409843445, 0.3952694535255432, 0.32776281237602234],
        ],
    },
    "synth_adversarial": {
        "grid_inputs_sha": [
            "82c95ade27d1353f01e60c1f5786bc5c556af4950e15c3069430a330c1965007",
            "a6050fcbeae981769423c93a828dcfc05a819f6e3ae738a37af4d1f906695432",
            "1ac19be6d3291fa28ea90facf20b9a4698258c3a7c33a3243ccb761e8cdf77b8",
            "0b449271fd1144706bf5906e35493614c6a9bacc6c4ac786e1ab8f8268f9ea0c",
            "0611ee2105581d00bd875ef16389c306c829c847970cb9e1f9a987ff54924b7b",
            "3c3b3606ac66e12c31d4dafc3b17441f2d228d7df0cd0c1504055a67ce625c7d",
        ],
        "onsets_sha": [
            "d1c40d4329d84bce7fc9204d29b7fe12a3cc2b03673d6055eba5df929de6ec51",
            "f556415afa20f0422b3c6ff5725604e124f916448eb0a377f4e2e4a08e3edeaa",
            "4ab65570aeeeb857c500812e57c52ccfa353d35b8150e3a1a053b13542507544",
        ],
        "beat_modes": "39773a13001d8224448d3e835a26417917634bf35ccf08ae40b51e1edfa59fbb",
        "neg_lead_beats": [
            -0.24120659932494137,
            0.7587192843854428,
            1.7589300015568734,
            2.7580344520509246,
            3.7579603357613087,
            4.757626574784517,
        ],
        "neg_lead_dbs": [1, 3, 5, 7, 9, 11],
        "neg_lead_onsets_sha": "0130746fabffb14a0386f0b7a7e88645ff5dd28feec4c9a39bf4555b31789464",
        "staves_sha": "83b7a880fb035ccab833c603719c895c740f549d568451ef797725da5f11a067",
        "staves_sum": 20,
        "cands_sha": {
            "bar_rem_q": "02e3ec02d3bc15b32f1c323904aeb8e85c228738342342f4f685c39fc8b4ab43",
            "eff_sound_dur_q": "7d7d6f1cdb23368391db39c36aba2ed3529829dfd8bbe7da70794c41a7224252",
            "eff_sound_dur_sec": "4672b05a1abd458bc1c12f63dee3db81d423a9da3d849cdb4312bb25957ffedc",
            "is_grace_out": "f556415afa20f0422b3c6ff5725604e124f916448eb0a377f4e2e4a08e3edeaa",
            "ob_key": "03417d6449cb20c334e6ff772fb3ed52c0cc91c85428be07f71ace95f539b2f3",
            "on_sec": "c79666ffaf776ed37805d6dfefe3ed50e12992aadadd60e44a03d1b12df6ffe8",
            "onset_q": "d8ea2f7293777ba784e0ce326af94f974eb987a32dbd8e246d4dc10569a4c4d5",
            "top_k_classes": "163b3278e3b24b6ebe44d8e6f02b7abbf1c37c9fab91b8397b8355a384cbfec3",
            "top_k_durs": "0cb3cef2ac37050538e3b67ce7b728cea69442d80ee0749ef4275a77b104009a",
            "under_pedal": "e1bfbcb8628b817d32bffe6d70f443cddc3c4457ca02a8b56766045c95a554aa",
        },
        "cands_r10_sha": {
            "base_scores": "ab02b93e9e219db7c0254b3a7871dbe29462ef822cde96762ba65ffa66e1cd60",
            "dur_probs": "9d608474cd23d8f95f75245cc5e521277b4e56c832366cb97e4b71bfd7df9df6",
            "raw_dur_probs": "7a99c5015cb7b509e2d54da777b4da991231f2732b2dc7f7274916ccea5e51c5",
            "top_k_scores": "9a5c82a593bbc859fbf29db2c9834a421f1a7211cd7d654aa767a005ff625817",
        },
        "uncoupled_dur_sha": [
            "0ec2a69df48fd116c293519bebe96a1dfeb68115c407f43b3805ee6d9f541183",
            "f556415afa20f0422b3c6ff5725604e124f916448eb0a377f4e2e4a08e3edeaa",
            "a24406d94a9a3c7b08e919cb4cbf5840d4c9c4f4ded24d08fcb51717e071be8c",
        ],
        "refine_pedonly_sha": [
            "7f329a6bd79861bd3def332612269275da81bae557c5be65bf09bb9375735036",
            "f556415afa20f0422b3c6ff5725604e124f916448eb0a377f4e2e4a08e3edeaa",
            "9013cda13cd59e5624e24e5fd01d95d22eb19dd07e7214c43d96e546b90cb4dc",
            "3b4cbc4465813a0f10ec856d73c942a64b65fc8aea993e63b69f54141a26dbf4",
        ],
        "voices_34": "7e0894254cd4b5efc856335c480fe132990a0eb696dffc6b5b6cf4f4f32a77df",
        "voices_514": "7e0894254cd4b5efc856335c480fe132990a0eb696dffc6b5b6cf4f4f32a77df",
        "coupled_voices": "da09b21eb131fbbca6b70d8c00afc7b1d3412f07c88c9b2e116815c1ff1a0a85",
        "coupled_dur_sha": [
            "7f329a6bd79861bd3def332612269275da81bae557c5be65bf09bb9375735036",
            "f556415afa20f0422b3c6ff5725604e124f916448eb0a377f4e2e4a08e3edeaa",
            "9013cda13cd59e5624e24e5fd01d95d22eb19dd07e7214c43d96e546b90cb4dc",
        ],
        "spelling_neural": "336b45f283414ea0a7884be0480bddcd7476a395c60938d975d6f7e1237f82fc",
        "spelling_ps13": "336b45f283414ea0a7884be0480bddcd7476a395c60938d975d6f7e1237f82fc",
        "parsimony": [
            2.02510245465614,
            0.0,
            0.02247191011235955,
            [0.12924686074256897, 0.5818116664886475, 0.2889414429664612],
        ],
    },
}


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _sha_r10(arr: np.ndarray) -> str:
    r = np.round(np.asarray(arr, dtype=np.float64), 10)
    r[r == 0.0] = 0.0
    return hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest()


def _sha_json(val: Any) -> str:
    return hashlib.sha256(json.dumps(val).encode("utf-8")).hexdigest()


def _make_4_4_grid(num_bars: int = 4, ibi: float = 0.5, pickup_beats: int = 0) -> BeatGridV2:
    nb = num_bars * 4 + 1 + pickup_beats
    beats = [float(i) * ibi for i in range(nb)]
    dbs = list(range(pickup_beats, nb, 4))
    segs = [MetreSegment(0, len(dbs) + 2, 2, 0, 1.0)]
    return BeatGridV2(beats, dbs, segs, pickup_beats, 60.0 / ibi, [1.0] * nb)


def _build_synthetic_logits(
    name: str, notes: list[NoteEvent], score_notes: list[dict], b_pos: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seed = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    n = len(notes)

    onset_logits = rng.normal(-4.0, 0.7, size=(n, NUM_ONSET_CLASSES)).astype(np.float32)
    for i, sn in enumerate(score_notes):
        near_b = round(float(b_pos[i]))
        delta = float(sn["onset_beat"]) - float(near_b)
        oc = nearest_onset_class(delta, bool(sn["is_grace"]))
        onset_logits[i, oc] += 7.0
    if n >= 10:
        onset_logits[min(5, n - 1), ONSET_CLASS_FALLBACK] += 9.0
        onset_logits[min(8, n - 1), ONSET_CLASS_GRACE] += 9.0

    staff_logits = rng.normal(-2.0, 0.5, size=(n, 2)).astype(np.float32)
    for i, sn in enumerate(score_notes):
        staff_logits[i, 0 if int(sn["staff"]) == 1 else 1] += 4.5

    dur_logits = rng.normal(-4.0, 0.7, size=(n, NUM_DURATION_CLASSES)).astype(np.float32)
    dur_log_q = np.zeros((n,), dtype=np.float32)
    for i, sn in enumerate(score_notes):
        dq = max(0.0625, float(sn["duration_quarter"]))
        dc = nearest_duration_class(dq)
        dur_logits[i, dc] += 6.0
        if dc + 1 < NUM_DURATION_CLASSES - 1:
            dur_logits[i, dc + 1] += 4.6
        dur_log_q[i] = math.log2(dq)

    v34 = rng.normal(-4.0, 0.8, size=(n, 34)).astype(np.float32)
    v514 = rng.normal(-4.0, 0.8, size=(n, M2_WINDOW_NOTES + 2)).astype(np.float32)
    last_sv: Dict[Tuple[int, int], int] = {}
    for i, sn in enumerate(score_notes):
        key = (int(sn["staff"]), int(sn["voice"]))
        if key in last_sv:
            prev_i = last_sv[key]
            lag = i - prev_i
            if 1 <= lag <= M2_VOICE_LOOKBACK:
                v34[i, lag - 1] += 6.0
            if prev_i < M2_WINDOW_NOTES and i > prev_i:
                v514[i, prev_i] += 6.0
        else:
            v34[i, 32] += 5.0
            v514[i, M2_WINDOW_NOTES] += 5.0
        last_sv[key] = i

    steps = ["C", "D", "E", "F", "G", "A", "B"]
    sp_logits = rng.normal(-3.0, 0.7, size=(n, NUM_SPELLING_STEPS)).astype(np.float32)
    for i, sn in enumerate(score_notes):
        sp_logits[i, steps.index(sn["step"])] += 6.0

    return onset_logits, staff_logits, dur_logits, dur_log_q, v34, v514, sp_logits


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 golden fixture dir unavailable in sandbox")
@pytest.mark.parametrize("name", sorted(PHASE0_PYTHON_REFS.keys()))
def test_phase0_golden_m2_decode_differential_parity(name: str) -> None:
    meta = json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    with np.load(FIXTURE_DIR / f"{name}_tensors.npz", allow_pickle=False) as npz:
        ev = np.array(npz["m1_event_probs"])

    notes = sorted(
        sanitize_note_events([NoteEvent(**x) for x in meta["notes_in"]]),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    pedals = sorted(
        sanitize_pedal_intervals([PedalInterval(**x) for x in meta["pedals_in"]]),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )
    w_notes, w_pedals, _ = trim_performance_silence(notes, pedals)
    sem = float(meta["offset_semantics"])
    wg = meta["work_grid_v2"]
    confs = [
        float(ev[int(round(t * 50.0)), 1] + ev[int(round(t * 50.0)), 2])
        if 0 <= int(round(t * 50.0)) < len(ev)
        else 0.5
        for t in wg["beats_sec"]
    ]
    work_grid = BeatGridV2(
        wg["beats_sec"],
        wg["downbeat_indices"],
        [MetreSegment(**s) for s in wg["metre_segments"]],
        int(meta["grid_v2"]["pickup_beats"]),
        float(meta["grid_v2"]["tempo_bpm_median"]),
        confs,
    )
    score_notes = meta["score"]["notes"]
    ref = PHASE0_PYTHON_REFS[name]

    bp, bib, ibi, gid, qpb, conf = extract_note_grid_inputs(w_notes, w_pedals, work_grid, offset_semantics=sem)
    assert [_sha_arr(a) for a in (bp, bib, ibi, gid, qpb, conf)] == ref["grid_inputs_sha"]

    on_lg, st_lg, du_lg, du_lq, v34_lg, v514_lg, sp_lg = _build_synthetic_logits(name, w_notes, score_notes, bp)

    ob, ig, oc, bm = decode_onsets_structured(w_notes, bp, on_lg, work_grid, allow_negative_lead=False)
    assert [_sha_arr(ob), _sha_arr(ig), _sha_arr(oc)] == ref["onsets_sha"]
    assert _sha_json(sorted((int(k), v) for k, v in bm.items())) == ref["beat_modes"]

    on_lg_neg = on_lg.copy()
    on_lg_neg[0, :] = -10.0
    on_lg_neg[0, 0] = 10.0
    ob_neg, ig_neg, _, bm_neg = decode_onsets_structured(
        w_notes, bp, on_lg_neg, work_grid, allow_negative_lead=True
    )
    eff_grid, ob_resolved, _, _ = resolve_negative_lead_effective_grid(work_grid, ob_neg, ig_neg, bm_neg)
    assert np.allclose(eff_grid.beats_sec[:6], ref["neg_lead_beats"], rtol=0.0, atol=1e-12)
    assert eff_grid.downbeat_indices[:6] == ref["neg_lead_dbs"]
    assert _sha_arr(ob_resolved) == ref["neg_lead_onsets_sha"]

    st_ids = decode_staves_viterbi(w_notes, ob, st_lg)
    assert _sha_arr(st_ids) == ref["staves_sha"]
    assert int(np.sum(st_ids)) == ref["staves_sum"]

    cands = compute_duration_candidates(
        w_notes,
        work_grid,
        ob,
        du_lg,
        du_lq,
        ig,
        pedals=w_pedals,
        offset_semantics=sem,
        reg_weight=0.25,
        top_k=4,
    )
    assert {k: _sha_arr(cands[k]) for k in sorted(ref["cands_sha"].keys())} == ref["cands_sha"]
    assert {k: _sha_r10(cands[k]) for k in sorted(ref["cands_r10_sha"].keys())} == ref["cands_r10_sha"]

    dq_unc, ig_unc, dc_unc = decode_durations_structured(
        w_notes,
        work_grid,
        ob,
        st_ids,
        du_lg,
        du_lq,
        ig,
        pedals=w_pedals,
        offset_semantics=sem,
        reg_weight=0.25,
        chord_dur_pool_w=0.15,
    )
    assert [_sha_arr(dq_unc), _sha_arr(ig_unc), _sha_arr(dc_unc)] == ref["uncoupled_dur_sha"]

    meas_arr, bib_arr, qpbs_arr, _ = work_grid.beats_to_bars_and_beats(ob)
    on_q_arr = work_grid.beats_to_quarters(ob)
    base_qnotes = [
        QuantizedNote(
            nt.note_id,
            nt.pitch,
            nt.onset_sec,
            nt.offset_sec,
            nt.velocity,
            float(ob[i]),
            float(cands["top_k_durs"][i, 0]) / max(0.0625, float(qpbs_arr[i])),
            float(on_q_arr[i]),
            float(cands["top_k_durs"][i, 0]),
            int(meas_arr[i]),
            float(bib_arr[i]),
            3 if bm.get(int(math.floor(float(ob[i]))), "binary") == "ternary" else 4,
            int(st_ids[i]) + 1,
            1,
            is_grace=bool(ig[i]),
            under_pedal=bool(cands["under_pedal"][i]),
        )
        for i, nt in enumerate(w_notes)
    ]

    q34 = copy.deepcopy(base_qnotes)
    assign_voices_structured(
        q34,
        voice_logits=v34_lg,
        full_window_pointer=False,
        max_voices_per_staff=3,
        dur_probs=cands["dur_probs"],
    )
    assert _sha_json([q.voice for q in q34]) == ref["voices_34"]

    q514 = copy.deepcopy(base_qnotes)
    assign_voices_structured(
        q514,
        voice_logits=v514_lg,
        full_window_pointer=True,
        max_voices_per_staff=3,
        dur_probs=cands["dur_probs"],
    )
    assert _sha_json([q.voice for q in q514]) == ref["voices_514"]

    dq_ref, ig_ref, dc_ref, adj_ref = refine_durations_by_voice_lane(
        cands,
        st_ids,
        np.array([q.voice for q in q514], dtype=np.int64),
        chord_dur_pool_w=0.15,
        pedal_only_lane=True,
        return_scores=True,
    )
    assert [_sha_arr(dq_ref), _sha_arr(ig_ref), _sha_arr(dc_ref), _sha_r10(adj_ref)] == ref[
        "refine_pedonly_sha"
    ]

    qcpl = copy.deepcopy(base_qnotes)
    dq_cpl, ig_cpl, dc_cpl = decode_durations_and_voices_coupled(
        w_notes,
        work_grid,
        ob,
        st_ids,
        du_lg,
        du_lq,
        ig,
        qcpl,
        voice_logits=v514_lg,
        full_window_pointer=True,
        pedals=w_pedals,
        offset_semantics=sem,
        reg_weight=0.25,
        chord_dur_pool_w=0.15,
        second_voice_pass=True,
    )
    assert _sha_json([q.voice for q in qcpl]) == ref["coupled_voices"]
    assert [_sha_arr(dq_cpl), _sha_arr(ig_cpl), _sha_arr(dc_cpl)] == ref["coupled_dur_sha"]

    pitches = [nt.pitch for nt in w_notes]
    sp_neu = decode_pitch_spelling_neural(pitches, sp_lg)
    sp_ps = decode_pitch_spelling_neural(pitches, None, key_fifths=int(meta["score"]["key_fifths"]))
    assert _sha_json([list(t) for t in sp_neu]) == ref["spelling_neural"]
    assert _sha_json([list(t) for t in sp_ps]) == ref["spelling_ps13"]

    p1_cfg = Model2Config(
        d_model=16,
        num_heads=2,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    p1_model = TwoPassNoteRefinerNNX(p1_cfg, rngs=nnx.Rngs(0))
    nll, fb_r, ext_r, sc_p = score_grid_parsimony_with_pass1(
        w_notes,
        w_pedals,
        work_grid,
        p1_model,
        offset_semantics=sem,
        batch_size=2,
    )
    ref_nll, ref_fb, ref_ext, ref_sc = ref["parsimony"]
    assert math.isclose(nll, ref_nll, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(fb_r, ref_fb, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ext_r, ref_ext, rel_tol=1e-9, abs_tol=1e-9)
    assert np.allclose(sc_p, ref_sc, rtol=1e-5, atol=1e-5)


def test_empty_inputs_and_native_tables_parity() -> None:
    grid = _make_4_4_grid()
    bp, bib, ibi, gid, qpb, conf = extract_note_grid_inputs([], [], grid)
    assert all(a.shape == (0,) for a in (bp, bib, ibi, gid, qpb, conf))

    ob, ig, oc, bm = decode_onsets_structured([], bp, np.zeros((0, NUM_ONSET_CLASSES)), grid)
    assert ob.shape == (0,) and ig.shape == (0,) and oc.shape == (0,) and bm == {}

    st = decode_staves_viterbi([], ob, np.zeros((0, 2)))
    assert st.shape == (0,) and st.dtype == np.int32

    cands = compute_duration_candidates([], grid, ob, np.zeros((0, NUM_DURATION_CLASSES)), np.zeros((0,)), ig, top_k=3)
    assert cands["base_scores"].shape == (0, NUM_DURATION_CLASSES - 1)
    assert cands["top_k_classes"].shape == (0, 3)

    dq, ig_d, dc = decode_durations_structured([], grid, ob, st, np.zeros((0, NUM_DURATION_CLASSES)), np.zeros((0,)), ig)
    assert dq.shape == (0,) and ig_d.shape == (0,) and dc.shape == (0,)

    q_empty: list[QuantizedNote] = []
    assign_voices_structured(q_empty)
    dq_c, ig_c, dc_c = decode_durations_and_voices_coupled(
        [], grid, ob, st, np.zeros((0, NUM_DURATION_CLASSES)), np.zeros((0,)), ig, q_empty
    )
    assert dq_c.shape == (0,) and ig_c.shape == (0,) and dc_c.shape == (0,)
    assert decode_pitch_spelling_neural([], None) == []

    class _DummyModel:
        def predict_pass1(self, xs, ms, deterministic=True):
            raise AssertionError("should not run on empty notes")

    nll, fb, ext, sp = score_grid_parsimony_with_pass1([], [], grid, _DummyModel())
    assert nll == 0.0 and fb == 0.0 and ext == 0.0
    assert np.allclose(sp, [0.0, 1.0, 0.0])

    # Precomputed tables & helpers match Python vocab definitions
    assert np.allclose(m2d._DUR_24_TUPLE, _native.m2_duration_vocab_24())
    mask = _native.m2_valid_spelling_mask()
    assert mask.shape == (12, NUM_SPELLING_STEPS)
    assert bool(mask[0, 0]) and not bool(mask[0, 2])
    assert math.isclose(m2d._seq_mean_f64([0.25, 0.5, 0.75]), 0.5, rel_tol=0.0, abs_tol=1e-15)


@pytest.mark.parametrize("seed", [7, 42, 1234])
def test_randomized_decode_invariants_and_parsimony_batch_invariance(seed: int) -> None:
    rng = np.random.default_rng(seed)
    grid = _make_4_4_grid(num_bars=6, ibi=0.5, pickup_beats=0)
    n = 36
    notes = []
    t_cur = 0.0
    for i in range(n):
        if i % 3 != 0:
            t_cur += float(rng.uniform(0.08, 0.25))
        else:
            t_cur += 0.004  # induce multi-note chord clusters
        p = int(rng.integers(38, 86))
        dur = float(rng.uniform(0.12, 0.9))
        notes.append(NoteEvent(t_cur, t_cur + dur, p, 80, f"r{i}"))
    notes.sort(key=lambda x: (x.onset_sec, x.pitch, x.note_id))

    bp, _, _, _, _, _ = extract_note_grid_inputs(notes, [], grid)
    onset_logits = rng.normal(-3.0, 0.8, size=(n, NUM_ONSET_CLASSES))
    for i, b in enumerate(bp):
        onset_logits[i, nearest_onset_class(float(b) - round(float(b)), False)] += 4.5
    onset_logits[1, ONSET_CLASS_FALLBACK] = 9.0
    onset_logits[5, ONSET_CLASS_GRACE] = 9.0
    ob, ig, oc, bm = decode_onsets_structured(notes, bp, onset_logits, grid, allow_negative_lead=False)
    assert ob.shape == (n,) and ig.shape == (n,) and oc.shape == (n,)
    assert np.all(np.isfinite(ob)) and np.all(ob[~ig] >= -1e-9)
    assert bool(ig[5]) and oc[1] == ONSET_CLASS_FALLBACK
    # Fallback note is bracketed monotonically between its non-grace neighbors
    assert ob[0] - 1e-9 <= ob[1] <= ob[2] + 1e-9
    assert all(v in ("binary", "ternary") for v in bm.values())

    # Negative-lead lock guard check
    neg_ob = ob.copy()
    neg_ob[0] = -1.0
    ig0 = ig.copy()
    ig0[0] = False
    eff_free, ob_free, _, shift_free = resolve_negative_lead_effective_grid(grid, neg_ob, ig0, bm)
    assert shift_free == 1 and len(eff_free.beats_sec) == len(grid.beats_sec) + 1
    assert np.all(ob_free >= 0.0)

    locked = BeatGridV2(
        grid.beats_sec,
        grid.downbeat_indices,
        grid.metre_segments,
        grid.pickup_beats,
        grid.tempo_bpm_median,
        grid.beat_confidences,
        locks=[UserOverrideLock(kind="downbeat", time_sec=0.0)],
    )
    eff_lk, ob_lk, _, shift_lk = resolve_negative_lead_effective_grid(locked, neg_ob, ig0, bm)
    assert shift_lk == 0 and len(eff_lk.beats_sec) == len(grid.beats_sec) and ob_lk[0] == 0.0

    # Staff & duration & coupled voice decode invariants
    staff_logits = rng.normal(0.0, 2.0, size=(n, 2))
    st_ids = decode_staves_viterbi(notes, ob, staff_logits)
    assert set(st_ids.tolist()).issubset({0, 1})

    dur_logits = rng.normal(-1.0, 1.5, size=(n, NUM_DURATION_CLASSES))
    dur_log_q = np.log2(np.maximum(0.0625, np.array([nt.offset_sec - nt.onset_sec for nt in notes]) * 2.0))
    cands = compute_duration_candidates(notes, grid, ob, dur_logits, dur_log_q, ig, reg_weight=0.2, top_k=4)
    assert cands["top_k_classes"].shape == (n, 4)

    meas_arr, bib_arr, qpbs_arr, _ = grid.beats_to_bars_and_beats(ob)
    on_q_arr = grid.beats_to_quarters(ob)
    qnotes = [
        QuantizedNote(
            nt.note_id,
            nt.pitch,
            nt.onset_sec,
            nt.offset_sec,
            nt.velocity,
            float(ob[i]),
            float(cands["top_k_durs"][i, 0]) / max(0.0625, float(qpbs_arr[i])),
            float(on_q_arr[i]),
            float(cands["top_k_durs"][i, 0]),
            int(meas_arr[i]),
            float(bib_arr[i]),
            4,
            int(st_ids[i]) + 1,
            1,
            is_grace=bool(ig[i]),
        )
        for i, nt in enumerate(notes)
    ]
    v_logits = rng.normal(0.0, 2.0, size=(n, 34))
    dq_cpl, ig_cpl, dc_cpl = decode_durations_and_voices_coupled(
        notes,
        grid,
        ob,
        st_ids,
        dur_logits,
        dur_log_q,
        ig,
        qnotes,
        voice_logits=v_logits,
        full_window_pointer=False,
        reg_weight=0.2,
        chord_dur_pool_w=0.1,
    )
    assert dq_cpl.shape == (n,) and ig_cpl.shape == (n,) and dc_cpl.shape == (n,)
    assert all(1 <= q.voice <= 3 for q in qnotes)
    assert all(q.duration_quarter > 0.0 for q in qnotes)

    # Parsimony scoring batch-size invariance (window outputs deterministic function of padded inputs)
    import jax.numpy as jnp

    class _DetPass1Model(nnx.Module):
        def __call__(self, xs, ms, deterministic: bool = True):
            del ms, deterministic
            base = jnp.sum(xs, axis=-1, keepdims=True) * 0.05
            on = jnp.broadcast_to(base, (xs.shape[0], xs.shape[1], NUM_ONSET_CLASSES))
            on = on.at[:, :, 13].add(2.5)
            m0 = jnp.mean(xs[:, :, 0], axis=-1)
            sc = jnp.stack([m0, m0 + 1.2, m0 - 0.8], axis=-1)
            return {"onset_logits": on, "scale_logits": sc}

    m_det = _DetPass1Model()
    r1 = score_grid_parsimony_with_pass1(notes, [], grid, m_det, batch_size=1)
    r4 = score_grid_parsimony_with_pass1(notes, [], grid, m_det, batch_size=4)
    assert math.isclose(r1[0], r4[0], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(r1[1], r4[1], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(r1[2], r4[2], rel_tol=0.0, abs_tol=1e-12)
    assert np.allclose(r1[3], r4[3], rtol=0.0, atol=1e-6)


def test_dynamic_partition_overflow_and_next_group_gaps() -> None:
    # 5 simultaneous notes on staff 1 tests dynamic chord partition fallback (>4 notes)
    grid = _make_4_4_grid(2, 0.5, 0)
    pitches = [60, 64, 67, 71, 74]
    qnotes = [
        QuantizedNote(
            f"c{i}",
            p,
            0.0,
            0.4,
            80,
            0.0,
            1.0,
            0.0,
            1.0,
            0,
            0.0,
            4,
            1,
            1,
        )
        for i, p in enumerate(pitches)
    ]
    v_logits = np.zeros((5, 34), dtype=np.float32)
    v_logits[:, 32] = 2.0
    assign_voices_structured(qnotes, voice_logits=v_logits, max_voices_per_staff=3)
    assert all(1 <= q.voice <= 3 for q in qnotes)
    # _native.m2_compute_next_group_gaps edge case with grace-only final group
    gk = np.array([0, 0, 0, 0], dtype=np.int64)
    obk = np.array([0, 0, 10000, 20000], dtype=np.int64)
    oq = np.array([0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    os = np.array([0.0, 0.0, 0.5, 1.0], dtype=np.float64)
    ig = np.array([False, False, True, False], dtype=bool)
    nq, ns = m2d._compute_next_group_gaps(gk, obk, oq, os, ignore_mask=ig)
    assert np.allclose(nq[:2], 2.0) and np.allclose(ns[:2], 1.0)
    assert np.allclose(nq[2:], 16.0) and np.allclose(ns[2:], 4.0)
    del grid


def test_astra_review_regressions_sparse_precomputed_shapes_and_debug() -> None:
    from types import SimpleNamespace

    # 1. Sparse edge_sum/edge_w remains active when _precomputed_voice_tables has no dense pointer table
    pitches = [43, 40, 60, 64]
    oqs = [6.5, 12.75, 15.75, 21.25]
    q1 = [
        SimpleNamespace(voice=1, staff=1, pitch=p, onset_quarter=oq, duration_quarter=1.0, is_grace=False)
        for p, oq in zip(pitches, oqs)
    ]
    q2 = copy.deepcopy(q1)
    es = {(i, i - 1): 0.0 for i in range(1, 4)}
    ew = {k: 1.0 for k in es}
    pre = m2d._prepare_voice_edge_tables(4, [1, 1, 1, 1], None, None, None, None)
    assign_voices_structured(q1, edge_sum=es, edge_w=ew)
    assign_voices_structured(q2, edge_sum=es, edge_w=ew, _precomputed_voice_tables=pre)
    assert [x.voice for x in q1] == [x.voice for x in q2] == [1, 1, 1, 1]

    # 2. Malformed voice table row counts raise ValueError rather than panicking across PyO3
    with pytest.raises(ValueError, match="voice_logits rows"):
        assign_voices_structured(copy.deepcopy(q1), voice_logits=np.zeros((2, 34), dtype=np.float32))
    with pytest.raises(ValueError, match="voice_lookback_logp rows"):
        assign_voices_structured(copy.deepcopy(q1), voice_lookback_logp=np.zeros((2, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="acc_v_spec expected shape"):
        assign_voices_structured(copy.deepcopy(q1), acc_v_spec=np.zeros((2, 2), dtype=np.float64))

    grid = _make_4_4_grid(num_bars=2, ibi=0.5, pickup_beats=0)
    grid.debug = {"hypothesis_kind": "opening_phase_half_shift", "score": 42.5}
    notes = [
        NoteEvent(0.25 * i, 0.25 * i + 0.2, p, 80, f"a{i}")
        for i, p in enumerate(pitches)
    ]
    ob = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    st = np.zeros((4,), dtype=np.int32)
    dl = np.zeros((4, NUM_DURATION_CLASSES), dtype=np.float64)
    dlq = np.zeros((4,), dtype=np.float64)
    ig = np.zeros((4,), dtype=bool)
    with pytest.raises(ValueError, match="voice_logits rows"):
        decode_durations_and_voices_coupled(
            notes,
            grid,
            np.maximum(0.0, ob),
            st,
            dl,
            dlq,
            ig,
            copy.deepcopy(q1),
            voice_logits=np.zeros((2, 34), dtype=np.float32),
        )

    # 3. resolve_negative_lead_effective_grid preserves full grid.debug metadata (including strings)
    eff_grid, ob_res, _, lead_shift = resolve_negative_lead_effective_grid(grid, ob, ig, {0: "binary"})
    assert lead_shift == 1
    assert np.all(ob_res >= 0.0)
    assert eff_grid.debug == {"hypothesis_kind": "opening_phase_half_shift", "score": 42.5}
