#include "midi_to_score.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT_TRUE(cond)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "ASSERT_TRUE failed at %s:%d: %s\n",                \
                    __FILE__, __LINE__, #cond);                                 \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define ASSERT_EQ_I32(lhs, rhs)                                                 \
    do {                                                                        \
        int32_t _l = (int32_t)(lhs);                                            \
        int32_t _r = (int32_t)(rhs);                                            \
        if (_l != _r) {                                                         \
            fprintf(stderr, "ASSERT_EQ failed at %s:%d: %d != %d\n",            \
                    __FILE__, __LINE__, _l, _r);                                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define ASSERT_EQ_U32(lhs, rhs)                                                 \
    do {                                                                        \
        uint32_t _l = (uint32_t)(lhs);                                          \
        uint32_t _r = (uint32_t)(rhs);                                          \
        if (_l != _r) {                                                         \
            fprintf(stderr, "ASSERT_EQ failed at %s:%d: %u != %u\n",            \
                    __FILE__, __LINE__, _l, _r);                                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static char *dup_cstr(const char *s) {
    size_t n = strlen(s) + 1;
    char *copy = (char *)malloc(n);
    if (copy != NULL) {
        memcpy(copy, s, n);
    }
    return copy;
}

typedef struct OwnedTensor {
    const char *name;
    float *storage;
    MTS_TensorView view;
} OwnedTensor;

static OwnedTensor make_strided_f32_tensor(
    const char *name,
    uint32_t rank,
    uint64_t d0,
    uint64_t d1,
    uint64_t d2,
    const float *dense_src
) {
    OwnedTensor out;
    memset(&out, 0, sizeof(out));
    out.name = name;
    out.view.dtype = MTS_DTYPE_F32;
    out.view.rank = rank;
    out.view.shape[0] = d0;
    out.view.shape[1] = d1;
    out.view.shape[2] = d2;

    uint64_t dims[3] = {d0, d1, d2};
    uint64_t padded_stride = 2; /* Non-contiguous stride >= 2 on innermost axis */
    if (rank == 2) {
        out.view.strides[1] = padded_stride;
        out.view.strides[0] = d1 * padded_stride + 3;
    } else if (rank == 3) {
        out.view.strides[2] = padded_stride;
        out.view.strides[1] = d2 * padded_stride + 2;
        out.view.strides[0] = d1 * out.view.strides[1] + 5;
    } else {
        fprintf(stderr, "unsupported rank in test helper: %u\n", rank);
        exit(1);
    }

    uint64_t max_off = 0;
    for (uint32_t r = 0; r < rank; ++r) {
        if (dims[r] > 1) {
            max_off += (dims[r] - 1) * out.view.strides[r];
        }
    }
    uint64_t total_alloc = max_off + 1;
    out.storage = (float *)calloc((size_t)total_alloc, sizeof(float));
    ASSERT_TRUE(out.storage != NULL);

    if (rank == 2) {
        for (uint64_t i = 0; i < d0; ++i) {
            for (uint64_t j = 0; j < d1; ++j) {
                uint64_t dst_idx = i * out.view.strides[0] + j * out.view.strides[1];
                out.storage[dst_idx] = dense_src[i * d1 + j];
            }
        }
    } else {
        for (uint64_t i = 0; i < d0; ++i) {
            for (uint64_t j = 0; j < d1; ++j) {
                for (uint64_t k = 0; k < d2; ++k) {
                    uint64_t dst_idx = i * out.view.strides[0]
                                     + j * out.view.strides[1]
                                     + k * out.view.strides[2];
                    out.storage[dst_idx] = dense_src[(i * d1 + j) * d2 + k];
                }
            }
        }
    }

    out.view.data = out.storage;
    out.view.byte_length = total_alloc * (uint64_t)sizeof(float);
    return out;
}

static void free_owned_tensors(OwnedTensor *items, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        free(items[i].storage);
        items[i].storage = NULL;
    }
}

/* Fill zero/crisp-pulse dummy model outputs for `model` (same values as the main scenario below). */
static size_t build_dummy_outputs(uint32_t model, uint64_t bs, uint64_t sl,
                                  OwnedTensor *out_tensors) {
    size_t out_count = 0;
    if (model == MTS_MODEL_MODEL1) {
        uint64_t tw = sl / 2u;
        size_t n_ev = (size_t)(bs * sl * 3u);
        size_t n_ibi = (size_t)(bs * sl * 49u);
        size_t n_ph = (size_t)(bs * sl * 2u);
        size_t n_1 = (size_t)(bs * sl);
        size_t n_grp = (size_t)(bs * tw * 10u);
        size_t n_wts = (size_t)(bs * tw * 18u);
        size_t n_chg = (size_t)(bs * tw);

        float *ev = (float *)calloc(n_ev, sizeof(float));
        float *ibi = (float *)calloc(n_ibi, sizeof(float));
        float *ph = (float *)calloc(n_ph, sizeof(float));
        float *sf = (float *)calloc(n_1, sizeof(float));
        float *sb = (float *)calloc(n_1, sizeof(float));
        float *grp = (float *)calloc(n_grp, sizeof(float));
        float *wts = (float *)calloc(n_wts, sizeof(float));
        float *chg = (float *)calloc(n_chg, sizeof(float));
        ASSERT_TRUE(ev && ibi && ph && sf && sb && grp && wts && chg);

        for (uint64_t b = 0; b < bs; ++b) {
            for (uint64_t f = 0; f < sl; f += 25u) {
                size_t idx = (size_t)((b * sl + f) * 3u);
                ev[idx + (((f / 25u) % 4u == 0u) ? 2u : 1u)] = 6.0f;
            }
            for (uint64_t f = 0; f < sl; ++f) {
                for (uint64_t k = 0; k < 49u; ++k) {
                    ibi[(b * sl + f) * 49u + k] = (k == 20u) ? 6.0f : -6.0f;
                }
            }
            for (uint64_t t = 0; t < tw; ++t) {
                for (uint64_t k = 0; k < 10u; ++k) {
                    grp[(b * tw + t) * 10u + k] = (k == 2u) ? 4.0f : -4.0f;
                }
                for (uint64_t k = 0; k < 18u; ++k) {
                    wts[(b * tw + t) * 18u + k] = (k == 0u) ? 4.0f : -4.0f;
                }
                chg[b * tw + t] = -5.0f;
            }
        }

        out_tensors[0] = make_strided_f32_tensor("event_logits", 3u, bs, sl, 3u, ev);
        out_tensors[1] = make_strided_f32_tensor("ibi_logits", 3u, bs, sl, 49u, ibi);
        out_tensors[2] = make_strided_f32_tensor("phase_sc", 3u, bs, sl, 2u, ph);
        out_tensors[3] = make_strided_f32_tensor("subframe", 2u, bs, sl, 1u, sf);
        out_tensors[4] = make_strided_f32_tensor("subbeat_logits", 2u, bs, sl, 1u, sb);
        out_tensors[5] = make_strided_f32_tensor("grouping_logits", 3u, bs, tw, 10u, grp);
        out_tensors[6] = make_strided_f32_tensor("written_ts_logits", 3u, bs, tw, 18u, wts);
        out_tensors[7] = make_strided_f32_tensor("ts_change_logits", 2u, bs, tw, 1u, chg);
        out_count = 8;

        free(ev); free(ibi); free(ph); free(sf); free(sb); free(grp); free(wts); free(chg);
    } else if (model == MTS_MODEL_BEAT_METRE) {
        float *db = (float *)calloc((size_t)(bs * sl), sizeof(float));
        float *grp = (float *)calloc((size_t)(bs * sl * 10u), sizeof(float));
        float *wts = (float *)calloc((size_t)(bs * sl * 18u), sizeof(float));
        float *oct = (float *)calloc((size_t)(bs * sl * 3u), sizeof(float));
        ASSERT_TRUE(db && grp && wts && oct);

        for (uint64_t b = 0; b < bs; ++b) {
            for (uint64_t i = 0; i < sl; ++i) {
                db[b * sl + i] = ((i % 4u) == 0u) ? 4.0f : -4.0f;
                for (uint64_t k = 0; k < 3u; ++k) {
                    oct[(b * sl + i) * 3u + k] = (k == 1u) ? 4.0f : -4.0f;
                }
            }
        }
        out_tensors[0] = make_strided_f32_tensor("downbeat_logits", 2u, bs, sl, 1u, db);
        out_tensors[1] = make_strided_f32_tensor("grouping_logits", 3u, bs, sl, 10u, grp);
        out_tensors[2] = make_strided_f32_tensor("written_ts_logits", 3u, bs, sl, 18u, wts);
        out_tensors[3] = make_strided_f32_tensor("octave_logits", 3u, bs, sl, 3u, oct);
        out_count = 4;

        free(db); free(grp); free(wts); free(oct);
    } else if (model == MTS_MODEL_MODEL2_PASS1) {
        size_t n_on = (size_t)(bs * 512u * 29u);
        size_t n_stf = (size_t)(bs * 512u * 2u);
        size_t n_scl = (size_t)(bs * 3u);
        float *on = (float *)calloc(n_on, sizeof(float));
        float *stf = (float *)calloc(n_stf, sizeof(float));
        float *scl = (float *)calloc(n_scl, sizeof(float));
        ASSERT_TRUE(on && stf && scl);

        for (uint64_t b = 0; b < bs; ++b) {
            for (uint64_t n = 0; n < 512u; ++n) {
                for (uint64_t k = 0; k < 29u; ++k) {
                    on[(b * 512u + n) * 29u + k] = (k == 13u) ? 4.0f : -4.0f;
                }
            }
            scl[b * 3u + 1u] = 5.0f;
        }
        out_tensors[0] = make_strided_f32_tensor("onset_logits", 3u, bs, 512u, 29u, on);
        out_tensors[1] = make_strided_f32_tensor("staff_logits", 3u, bs, 512u, 2u, stf);
        out_tensors[2] = make_strided_f32_tensor("scale_logits", 2u, bs, 3u, 1u, scl);
        out_count = 3;

        free(on); free(stf); free(scl);
    } else {
        ASSERT_EQ_U32(model, (uint32_t)MTS_MODEL_MODEL2_PASS2);
        size_t n_dur = (size_t)(bs * 512u * 25u);
        size_t n_dlq = (size_t)(bs * 512u);
        size_t n_sp = (size_t)(bs * 512u * 7u);
        size_t n_vo = (size_t)(bs * 512u * 514u);
        size_t n_ott = (size_t)(bs * 512u * 3u);
        float *dur = (float *)calloc(n_dur, sizeof(float));
        float *dlq = (float *)calloc(n_dlq, sizeof(float));
        float *sp = (float *)calloc(n_sp, sizeof(float));
        float *vo = (float *)calloc(n_vo, sizeof(float));
        float *ott = (float *)calloc(n_ott, sizeof(float));
        ASSERT_TRUE(dur && dlq && sp && vo && ott);

        for (uint64_t b = 0; b < bs; ++b) {
            for (uint64_t n = 0; n < 512u; ++n) {
                for (uint64_t k = 0; k < 25u; ++k) {
                    dur[(b * 512u + n) * 25u + k] = (k == 7u) ? 4.0f : -4.0f;
                }
            }
        }
        out_tensors[0] = make_strided_f32_tensor("duration_logits", 3u, bs, 512u, 25u, dur);
        out_tensors[1] = make_strided_f32_tensor("duration_log_q", 2u, bs, 512u, 1u, dlq);
        out_tensors[2] = make_strided_f32_tensor("spelling_logits", 3u, bs, 512u, 7u, sp);
        out_tensors[3] = make_strided_f32_tensor("voice_logits", 3u, bs, 512u, 514u, vo);
        out_tensors[4] = make_strided_f32_tensor("ottava_logits", 3u, bs, 512u, 3u, ott);
        out_count = 5;

        free(dur); free(dlq); free(sp); free(vo); free(ott);
    }

    return out_count;
}

/* Lock kinds are ABI: rhythm locks 1-5, notation locks (key / clef) 6-9. */
_Static_assert(MTS_LOCK_DOWNBEAT == 1, "MTS_LOCK_DOWNBEAT");
_Static_assert(MTS_LOCK_WRITTEN_TS == 5, "MTS_LOCK_WRITTEN_TS");
_Static_assert(MTS_LOCK_KEY_MAJOR == 6, "MTS_LOCK_KEY_MAJOR");
_Static_assert(MTS_LOCK_KEY_MINOR == 7, "MTS_LOCK_KEY_MINOR");
_Static_assert(MTS_LOCK_CLEF_TREBLE == 8, "MTS_LOCK_CLEF_TREBLE");
_Static_assert(MTS_LOCK_CLEF_BASS == 9, "MTS_LOCK_CLEF_BASS");
_Static_assert(MTS_MODEL_MODEL1_LONG == 5, "MTS_MODEL_MODEL1_LONG");

/* Run a full session with `locks` (notation locks only here) and return its MusicXML (malloc'd). */
static char *run_key_lock_session(MTS_Engine *engine, const MTS_NoteEvent *notes, uint32_t n,
                                  const MTS_PedalInterval *pedal, const MTS_UserLock *locks,
                                  uint32_t n_locks, char **score_json_out) {
    MTS_Session *sess = NULL;
    ASSERT_EQ_I32(
        mts_session_from_events(engine, notes, n, pedal, 1u, locks, n_locks, NULL, &sess),
        MTS_STATUS_OK
    );
    for (;;) {
        MTS_NextAction action;
        memset(&action, 0, sizeof(action));
        ASSERT_EQ_I32(mts_session_next(sess, &action), MTS_STATUS_OK);
        if (action.kind == MTS_ACTION_DONE) {
            mts_next_action_release(&action);
            break;
        }
        OwnedTensor out_tensors[8];
        MTS_NamedTensorView c_views[8];
        size_t out_count = build_dummy_outputs(
            action.request.model, (uint64_t)action.request.batch_size,
            (uint64_t)action.request.seq_len, out_tensors);
        for (size_t i = 0; i < out_count; ++i) {
            c_views[i].name = out_tensors[i].name;
            c_views[i].view = out_tensors[i].view;
        }
        ASSERT_EQ_I32(
            mts_session_submit(sess, action.request.request_id, c_views, (uint32_t)out_count),
            MTS_STATUS_OK
        );
        free_owned_tensors(out_tensors, out_count);
        mts_next_action_release(&action);
    }
    MTS_Result *res = NULL;
    ASSERT_EQ_I32(mts_session_take_result(sess, &res), MTS_STATUS_OK);
    const char *xml = NULL;
    ASSERT_EQ_I32(mts_result_musicxml(res, &xml, NULL), MTS_STATUS_OK);
    const char *sj = NULL;
    ASSERT_EQ_I32(mts_result_score_json(res, &sj, NULL), MTS_STATUS_OK);
    char *xml_copy = dup_cstr(xml);
    *score_json_out = dup_cstr(sj);
    ASSERT_TRUE(xml_copy != NULL && *score_json_out != NULL);
    /* re-engraving and layout engraving keep the pins, and metre evidence works on the same result */
    char *re_xml = NULL;
    ASSERT_EQ_I32(
        mts_result_re_engrave_musicxml(res, "{\"simplify\":\"easy\"}", &re_xml, NULL),
        MTS_STATUS_OK
    );
    ASSERT_TRUE(strstr(re_xml, "<fifths>-2</fifths>") != NULL);
    mts_string_free(re_xml);

    char *eng_xml = NULL;
    char *eng_layout = NULL;
    uint64_t eng_xml_len = 0, eng_layout_len = 0;
    ASSERT_EQ_I32(
        mts_result_engrave(res, "{\"detect_repeats\":false,\"include_notes\":true}", &eng_xml, &eng_xml_len, &eng_layout, &eng_layout_len),
        MTS_STATUS_OK
    );
    ASSERT_TRUE(eng_xml != NULL && eng_layout != NULL && eng_xml_len > 0 && eng_layout_len > 0);
    ASSERT_TRUE(strstr(eng_xml, "<fifths>-2</fifths>") != NULL);
    ASSERT_TRUE(strstr(eng_layout, "\"folded\":false") != NULL);
    ASSERT_TRUE(strstr(eng_layout, "\"printed_measures\"") != NULL);
    mts_string_free(eng_xml);
    mts_string_free(eng_layout);

    char *me_json = NULL;
    uint64_t me_len = 0;
    ASSERT_EQ_I32(mts_result_metre_evidence_json(res, 0.0, 10.0, &me_json, &me_len), MTS_STATUS_OK);
    ASSERT_TRUE(me_json != NULL && me_len > 0);
    ASSERT_TRUE(strstr(me_json, "\"schema_version\":1") != NULL);
    mts_string_free(me_json);

    mts_result_destroy(res);
    mts_session_destroy(sess);
    return xml_copy;
}

int main(void) {
    ASSERT_EQ_U32(mts_abi_version(), MTS_ABI_VERSION);

    /* Error path checks for engine create */
    MTS_Engine *bad_eng = NULL;
    ASSERT_EQ_I32(mts_engine_create(NULL, NULL), MTS_STATUS_NULL_POINTER);
    ASSERT_TRUE(mts_last_error_message() != NULL);

    ASSERT_EQ_I32(mts_engine_create("{\"schema_version\": 1}", &bad_eng), MTS_STATUS_CONFIG_ERROR);
    ASSERT_TRUE(bad_eng == NULL);
    ASSERT_TRUE(mts_last_error_message() != NULL);

    MTS_Engine *engine = NULL;
    ASSERT_EQ_I32(mts_engine_create(NULL, &engine), MTS_STATUS_OK);
    ASSERT_TRUE(engine != NULL);
    ASSERT_EQ_U32(mts_engine_schema_version(engine), 2u);
    ASSERT_TRUE(mts_engine_last_error(engine) == NULL);

    /* Buffer leasing + checked arithmetic checks */
    MTS_Buffer *buf = NULL;
    uint64_t buf_shape[3] = {1u, 16u, 8u};
    ASSERT_EQ_I32(mts_buffer_alloc_f32(3u, buf_shape, &buf), MTS_STATUS_OK);
    ASSERT_TRUE(buf != NULL);
    ASSERT_TRUE(mts_buffer_data_mut(buf) != NULL);

    MTS_Buffer *retained = mts_buffer_retain(buf);
    ASSERT_TRUE(retained != NULL);
    ASSERT_TRUE(mts_buffer_data_mut(buf) == NULL); /* Refcount > 1 disables unique mut */
    MTS_TensorView bview;
    memset(&bview, 0, sizeof(bview));
    ASSERT_EQ_I32(mts_buffer_view(retained, &bview), MTS_STATUS_OK);
    ASSERT_EQ_U32(bview.dtype, MTS_DTYPE_F32);
    ASSERT_EQ_U32(bview.rank, 3u);
    ASSERT_TRUE(bview.strides[0] == 128u && bview.strides[1] == 8u && bview.strides[2] == 1u);
    mts_buffer_release(buf);
    mts_buffer_release(retained);

    uint64_t overflow_shape[2] = {UINT64_MAX, 4u};
    MTS_Buffer *ovf_buf = NULL;
    ASSERT_EQ_I32(mts_buffer_alloc_f32(2u, overflow_shape, &ovf_buf), MTS_STATUS_INVALID_ARGUMENT);
    ASSERT_TRUE(ovf_buf == NULL);

    /* Session creation with notes, pedal, lock, and custom title/composer */
    MTS_NoteEvent notes[16];
    char id_buf[16][16];
    for (int i = 0; i < 16; ++i) {
        snprintf(id_buf[i], sizeof(id_buf[i]), "c_n%d", i);
        notes[i].onset_sec = 0.5 * (double)i;
        notes[i].offset_sec = 0.5 * (double)i + 0.45;
        notes[i].pitch = (i % 2 == 0) ? (60 + (i % 7)) : (48 + (i % 5));
        notes[i].velocity = 76;
        notes[i].note_id = id_buf[i];
    }
    MTS_PedalInterval pedal = {0.0, 4.0, 0.85};
    MTS_UserLock tempo_lock;
    memset(&tempo_lock, 0, sizeof(tempo_lock));
    tempo_lock.kind = MTS_LOCK_TEMPO_SCALE;
    tempo_lock.time_sec = 0.0;
    tempo_lock.has_float_value = 1;
    tempo_lock.float_value = 1.0;

    MTS_SessionOptions opts;
    ASSERT_EQ_I32(mts_session_options_default(&opts), MTS_STATUS_OK);
    opts.topk_rerank = 2u;
    opts.title = "C ABI Smoke";
    opts.composer = "Test Composer";

    MTS_Session *session = NULL;
    ASSERT_EQ_I32(
        mts_session_from_events(
            engine,
            notes, 16u,
            &pedal, 1u,
            &tempo_lock, 1u,
            &opts,
            &session
        ),
        MTS_STATUS_OK
    );
    ASSERT_TRUE(session != NULL);

    int tested_submit_errors = 0;
    for (;;) {
        MTS_NextAction action;
        memset(&action, 0, sizeof(action));
        ASSERT_EQ_I32(mts_session_next(session, &action), MTS_STATUS_OK);

        if (action.kind == MTS_ACTION_DONE) {
            mts_next_action_release(&action);
            break;
        }
        ASSERT_EQ_U32(action.kind, (uint32_t)MTS_ACTION_RUN_MODEL);
        ASSERT_TRUE(action.request.contract_key != NULL);
        ASSERT_TRUE(action.request.input_count >= 2u);
        ASSERT_TRUE(action.request.inputs != NULL);

        /* Retain an input buffer across mts_next_action_release() */
        MTS_Buffer *leased = mts_buffer_retain(action.request.inputs[0].buffer);
        ASSERT_TRUE(leased != NULL);

        uint64_t bs = (uint64_t)action.request.batch_size;
        uint64_t sl = (uint64_t)action.request.seq_len;
        OwnedTensor out_tensors[8];
        MTS_NamedTensorView c_views[8];
        size_t out_count = 0;

        if (action.request.model == MTS_MODEL_MODEL1) {
            uint64_t tw = sl / 2u;
            size_t n_ev = (size_t)(bs * sl * 3u);
            size_t n_ibi = (size_t)(bs * sl * 49u);
            size_t n_ph = (size_t)(bs * sl * 2u);
            size_t n_1 = (size_t)(bs * sl);
            size_t n_grp = (size_t)(bs * tw * 10u);
            size_t n_wts = (size_t)(bs * tw * 18u);
            size_t n_chg = (size_t)(bs * tw);

            float *ev = (float *)calloc(n_ev, sizeof(float));
            float *ibi = (float *)calloc(n_ibi, sizeof(float));
            float *ph = (float *)calloc(n_ph, sizeof(float));
            float *sf = (float *)calloc(n_1, sizeof(float));
            float *sb = (float *)calloc(n_1, sizeof(float));
            float *grp = (float *)calloc(n_grp, sizeof(float));
            float *wts = (float *)calloc(n_wts, sizeof(float));
            float *chg = (float *)calloc(n_chg, sizeof(float));
            ASSERT_TRUE(ev && ibi && ph && sf && sb && grp && wts && chg);

            for (uint64_t b = 0; b < bs; ++b) {
                for (uint64_t f = 0; f < sl; f += 25u) {
                    size_t idx = (size_t)((b * sl + f) * 3u);
                    ev[idx + (((f / 25u) % 4u == 0u) ? 2u : 1u)] = 6.0f;
                }
                for (uint64_t f = 0; f < sl; ++f) {
                    for (uint64_t k = 0; k < 49u; ++k) {
                        ibi[(b * sl + f) * 49u + k] = (k == 20u) ? 6.0f : -6.0f;
                    }
                }
                for (uint64_t t = 0; t < tw; ++t) {
                    for (uint64_t k = 0; k < 10u; ++k) {
                        grp[(b * tw + t) * 10u + k] = (k == 2u) ? 4.0f : -4.0f;
                    }
                    for (uint64_t k = 0; k < 18u; ++k) {
                        wts[(b * tw + t) * 18u + k] = (k == 0u) ? 4.0f : -4.0f;
                    }
                    chg[b * tw + t] = -5.0f;
                }
            }

            out_tensors[0] = make_strided_f32_tensor("event_logits", 3u, bs, sl, 3u, ev);
            out_tensors[1] = make_strided_f32_tensor("ibi_logits", 3u, bs, sl, 49u, ibi);
            out_tensors[2] = make_strided_f32_tensor("phase_sc", 3u, bs, sl, 2u, ph);
            out_tensors[3] = make_strided_f32_tensor("subframe", 2u, bs, sl, 1u, sf);
            out_tensors[4] = make_strided_f32_tensor("subbeat_logits", 2u, bs, sl, 1u, sb);
            out_tensors[5] = make_strided_f32_tensor("grouping_logits", 3u, bs, tw, 10u, grp);
            out_tensors[6] = make_strided_f32_tensor("written_ts_logits", 3u, bs, tw, 18u, wts);
            out_tensors[7] = make_strided_f32_tensor("ts_change_logits", 2u, bs, tw, 1u, chg);
            out_count = 8;

            free(ev); free(ibi); free(ph); free(sf); free(sb); free(grp); free(wts); free(chg);
        } else if (action.request.model == MTS_MODEL_BEAT_METRE) {
            float *db = (float *)calloc((size_t)(bs * sl), sizeof(float));
            float *grp = (float *)calloc((size_t)(bs * sl * 10u), sizeof(float));
            float *wts = (float *)calloc((size_t)(bs * sl * 18u), sizeof(float));
            float *oct = (float *)calloc((size_t)(bs * sl * 3u), sizeof(float));
            ASSERT_TRUE(db && grp && wts && oct);

            for (uint64_t b = 0; b < bs; ++b) {
                for (uint64_t i = 0; i < sl; ++i) {
                    db[b * sl + i] = ((i % 4u) == 0u) ? 4.0f : -4.0f;
                    for (uint64_t k = 0; k < 3u; ++k) {
                        oct[(b * sl + i) * 3u + k] = (k == 1u) ? 4.0f : -4.0f;
                    }
                }
            }
            out_tensors[0] = make_strided_f32_tensor("downbeat_logits", 2u, bs, sl, 1u, db);
            out_tensors[1] = make_strided_f32_tensor("grouping_logits", 3u, bs, sl, 10u, grp);
            out_tensors[2] = make_strided_f32_tensor("written_ts_logits", 3u, bs, sl, 18u, wts);
            out_tensors[3] = make_strided_f32_tensor("octave_logits", 3u, bs, sl, 3u, oct);
            out_count = 4;

            free(db); free(grp); free(wts); free(oct);
        } else if (action.request.model == MTS_MODEL_MODEL2_PASS1) {
            size_t n_on = (size_t)(bs * 512u * 29u);
            size_t n_stf = (size_t)(bs * 512u * 2u);
            size_t n_scl = (size_t)(bs * 3u);
            float *on = (float *)calloc(n_on, sizeof(float));
            float *stf = (float *)calloc(n_stf, sizeof(float));
            float *scl = (float *)calloc(n_scl, sizeof(float));
            ASSERT_TRUE(on && stf && scl);

            for (uint64_t b = 0; b < bs; ++b) {
                for (uint64_t n = 0; n < 512u; ++n) {
                    for (uint64_t k = 0; k < 29u; ++k) {
                        on[(b * 512u + n) * 29u + k] = (k == 13u) ? 4.0f : -4.0f;
                    }
                }
                scl[b * 3u + 1u] = 5.0f;
            }
            out_tensors[0] = make_strided_f32_tensor("onset_logits", 3u, bs, 512u, 29u, on);
            out_tensors[1] = make_strided_f32_tensor("staff_logits", 3u, bs, 512u, 2u, stf);
            out_tensors[2] = make_strided_f32_tensor("scale_logits", 2u, bs, 3u, 1u, scl);
            out_count = 3;

            free(on); free(stf); free(scl);
        } else {
            ASSERT_EQ_U32(action.request.model, (uint32_t)MTS_MODEL_MODEL2_PASS2);
            size_t n_dur = (size_t)(bs * 512u * 25u);
            size_t n_dlq = (size_t)(bs * 512u);
            size_t n_sp = (size_t)(bs * 512u * 7u);
            size_t n_vo = (size_t)(bs * 512u * 514u);
            size_t n_ott = (size_t)(bs * 512u * 3u);
            float *dur = (float *)calloc(n_dur, sizeof(float));
            float *dlq = (float *)calloc(n_dlq, sizeof(float));
            float *sp = (float *)calloc(n_sp, sizeof(float));
            float *vo = (float *)calloc(n_vo, sizeof(float));
            float *ott = (float *)calloc(n_ott, sizeof(float));
            ASSERT_TRUE(dur && dlq && sp && vo && ott);

            for (uint64_t b = 0; b < bs; ++b) {
                for (uint64_t n = 0; n < 512u; ++n) {
                    for (uint64_t k = 0; k < 25u; ++k) {
                        dur[(b * 512u + n) * 25u + k] = (k == 7u) ? 4.0f : -4.0f;
                    }
                }
            }
            out_tensors[0] = make_strided_f32_tensor("duration_logits", 3u, bs, 512u, 25u, dur);
            out_tensors[1] = make_strided_f32_tensor("duration_log_q", 2u, bs, 512u, 1u, dlq);
            out_tensors[2] = make_strided_f32_tensor("spelling_logits", 3u, bs, 512u, 7u, sp);
            out_tensors[3] = make_strided_f32_tensor("voice_logits", 3u, bs, 512u, 514u, vo);
            out_tensors[4] = make_strided_f32_tensor("ottava_logits", 3u, bs, 512u, 3u, ott);
            out_count = 5;

            free(dur); free(dlq); free(sp); free(vo); free(ott);
        }

        for (size_t i = 0; i < out_count; ++i) {
            c_views[i].name = out_tensors[i].name;
            c_views[i].view = out_tensors[i].view;
        }

        if (!tested_submit_errors) {
            tested_submit_errors = 1;
            /* Wrong dtype must fail while preserving pending request */
            c_views[0].view.dtype = MTS_DTYPE_F64;
            ASSERT_EQ_I32(
                mts_session_submit(session, action.request.request_id, c_views, (uint32_t)out_count),
                MTS_STATUS_INVALID_ARGUMENT
            );
            ASSERT_TRUE(mts_session_last_error(session) != NULL);
            c_views[0].view.dtype = MTS_DTYPE_F32;

            /* Stale request_id must fail */
            ASSERT_EQ_I32(
                mts_session_submit(session, action.request.request_id + 42u, c_views, (uint32_t)out_count),
                MTS_STATUS_INVALID_ARGUMENT
            );
        }

        int32_t sub_rc = mts_session_submit(session, action.request.request_id, c_views, (uint32_t)out_count);
        if (sub_rc != MTS_STATUS_OK) {
            fprintf(stderr, "mts_session_submit failed (model=%u): %s\n",
                    action.request.model,
                    mts_session_last_error(session) ? mts_session_last_error(session) : "<null>");
        }
        ASSERT_EQ_I32(sub_rc, MTS_STATUS_OK);

        free_owned_tensors(out_tensors, out_count);
        mts_next_action_release(&action);

        /* Retained input buffer lease must still yield valid view after mts_next_action_release */
        MTS_TensorView lease_view;
        memset(&lease_view, 0, sizeof(lease_view));
        ASSERT_EQ_I32(mts_buffer_view(leased, &lease_view), MTS_STATUS_OK);
        ASSERT_TRUE(lease_view.data != NULL);
        mts_buffer_release(leased);
    }

    MTS_Result *result = NULL;
    ASSERT_EQ_I32(mts_session_take_result(session, &result), MTS_STATUS_OK);
    ASSERT_TRUE(result != NULL);

    const char *xml_ptr = NULL;
    uint64_t xml_len = 0;
    ASSERT_EQ_I32(mts_result_musicxml(result, &xml_ptr, &xml_len), MTS_STATUS_OK);
    ASSERT_TRUE(xml_ptr != NULL && xml_len > 0);
    ASSERT_EQ_U32((uint32_t)strlen(xml_ptr), (uint32_t)xml_len);
    ASSERT_TRUE(strstr(xml_ptr, "<work-title>C ABI Smoke</work-title>") != NULL);

    const char *score_json = NULL;
    uint64_t score_len = 0;
    ASSERT_EQ_I32(mts_result_score_json(result, &score_json, &score_len), MTS_STATUS_OK);
    ASSERT_TRUE(score_json != NULL && score_len > 0);
    ASSERT_TRUE(strstr(score_json, "\"has_score\":true") != NULL);

    const char *diag_json = NULL;
    uint64_t diag_len = 0;
    ASSERT_EQ_I32(mts_result_diagnostics_json(result, &diag_json, &diag_len), MTS_STATUS_OK);
    ASSERT_TRUE(diag_json != NULL && diag_len > 0);
    ASSERT_TRUE(strstr(diag_json, "\"rerank_method\"") != NULL);

    char *re_xml = NULL;
    uint64_t re_len = 0;
    ASSERT_EQ_I32(
        mts_result_re_engrave_musicxml(
            result,
            "{\"simplify\":\"easy\",\"title\":\"Easy C Smoke\"}",
            &re_xml,
            &re_len
        ),
        MTS_STATUS_OK
    );
    ASSERT_TRUE(re_xml != NULL && re_len > 0);
    ASSERT_EQ_U32((uint32_t)strlen(re_xml), (uint32_t)re_len);
    ASSERT_TRUE(strstr(re_xml, "<work-title>Easy C Smoke</work-title>") != NULL);

    /* Engrave with layout: same MusicXML as the plain re-engrave, plus an owned layout JSON. */
    char *lay_xml = NULL;
    char *lay_json = NULL;
    uint64_t lay_xml_len = 0;
    uint64_t lay_json_len = 0;
    ASSERT_EQ_I32(
        mts_result_engrave(
            result,
            "{\"simplify\":\"easy\",\"title\":\"Easy C Smoke\",\"include_notes\":true}",
            &lay_xml,
            &lay_xml_len,
            &lay_json,
            &lay_json_len
        ),
        MTS_STATUS_OK
    );
    ASSERT_TRUE(lay_xml != NULL && lay_json != NULL);
    ASSERT_EQ_U32((uint32_t)lay_xml_len, (uint32_t)re_len);
    ASSERT_TRUE(strcmp(lay_xml, re_xml) == 0);
    ASSERT_EQ_U32((uint32_t)strlen(lay_json), (uint32_t)lay_json_len);
    ASSERT_TRUE(strstr(lay_json, "\"schema_version\":1") != NULL);
    ASSERT_TRUE(strstr(lay_json, "\"printed_measures\"") != NULL);
    ASSERT_TRUE(strstr(lay_json, "\"note_id\"") != NULL);
    mts_string_free(lay_xml);
    mts_string_free(lay_json);
    mts_string_free(re_xml);

    /* Contradictory options: both outputs stay NULL. */
    lay_xml = (char *)1;
    lay_json = (char *)1;
    ASSERT_EQ_I32(
        mts_result_engrave(
            result,
            "{\"detect_repeats\":false,\"repeat_config\":{\"min_bars\":8}}",
            &lay_xml,
            NULL,
            &lay_json,
            NULL
        ),
        MTS_STATUS_INVALID_ARGUMENT
    );
    ASSERT_TRUE(lay_xml == NULL && lay_json == NULL);

    char *bad_re_xml = NULL;
    ASSERT_EQ_I32(
        mts_result_re_engrave_musicxml(result, "{\"simplify\":\"invalid_mode\"}", &bad_re_xml, NULL),
        MTS_STATUS_INVALID_ARGUMENT
    );
    ASSERT_TRUE(bad_re_xml == NULL);
    ASSERT_TRUE(mts_result_last_error(result) != NULL);

    /* Metre evidence: owned JSON, ranked posteriors, argument validation */
    char *ev_json = NULL;
    uint64_t ev_len = 0;
    ASSERT_EQ_I32(mts_result_metre_evidence_json(result, 0.0, 1000.0, &ev_json, &ev_len), MTS_STATUS_OK);
    ASSERT_TRUE(ev_json != NULL && ev_len > 0);
    ASSERT_EQ_U32((uint32_t)strlen(ev_json), (uint32_t)ev_len);
    ASSERT_TRUE(strstr(ev_json, "\"schema_version\":1") != NULL);
    ASSERT_TRUE(strstr(ev_json, "\"source\":\"beat_metre\"") != NULL);
    ASSERT_TRUE(strstr(ev_json, "\"written_ts\":[{") != NULL);
    ASSERT_TRUE(strstr(ev_json, "\"pulse_grouping\":[{") != NULL);
    mts_string_free(ev_json);

    ev_json = NULL;
    ASSERT_EQ_I32(mts_result_metre_evidence_json(result, 5000.0, 6000.0, &ev_json, NULL), MTS_STATUS_OK);
    ASSERT_TRUE(strstr(ev_json, "\"sample_count\":0") != NULL);
    ASSERT_TRUE(strstr(ev_json, "\"written_ts\":[]") != NULL);
    mts_string_free(ev_json);

    ev_json = NULL;
    ASSERT_EQ_I32(mts_result_metre_evidence_json(result, 2.0, 2.0, &ev_json, &ev_len), MTS_STATUS_INVALID_ARGUMENT);
    ASSERT_TRUE(ev_json == NULL && ev_len == 0u);
    ASSERT_TRUE(mts_result_last_error(result) != NULL);
    ASSERT_EQ_I32(mts_result_metre_evidence_json(NULL, 0.0, 1.0, &ev_json, &ev_len), MTS_STATUS_NULL_POINTER);
    ASSERT_EQ_I32(mts_result_metre_evidence_json(result, 0.0, 1.0, NULL, &ev_len), MTS_STATUS_NULL_POINTER);

    mts_result_destroy(result);
    mts_session_destroy(session);

    /* Cancellation flow */
    MTS_Session *cancel_sess = NULL;
    ASSERT_EQ_I32(
        mts_session_from_events(engine, notes, 16u, &pedal, 1u, NULL, 0u, NULL, &cancel_sess),
        MTS_STATUS_OK
    );
    ASSERT_EQ_I32(mts_session_cancel(cancel_sess), MTS_STATUS_OK);
    MTS_NextAction cancel_act;
    memset(&cancel_act, 0, sizeof(cancel_act));
    ASSERT_EQ_I32(mts_session_next(cancel_sess, &cancel_act), MTS_STATUS_OK);
    ASSERT_EQ_U32(cancel_act.kind, (uint32_t)MTS_ACTION_CANCELLED);
    mts_next_action_release(&cancel_act);

    MTS_Result *cancel_res = NULL;
    ASSERT_EQ_I32(mts_session_take_result(cancel_sess, &cancel_res), MTS_STATUS_CANCELLED);
    ASSERT_TRUE(cancel_res == NULL);
    mts_session_destroy(cancel_sess);

    /* Notation locks (kinds 6-9): a separate session with a key lock for the whole piece. */
    {
        MTS_UserLock key_lock;
        memset(&key_lock, 0, sizeof(key_lock));
        key_lock.kind = MTS_LOCK_KEY_MAJOR;
        key_lock.time_sec = 0.0;
        key_lock.has_int_value = 1;
        key_lock.int_value = -2; /* B-flat major */
        char *kl_json = NULL;
        char *kl_xml = run_key_lock_session(engine, notes, 16u, &pedal, &key_lock, 1u, &kl_json);
        ASSERT_TRUE(strstr(kl_xml, "<fifths>-2</fifths>") != NULL);
        ASSERT_TRUE(strstr(kl_json, "\"notation_locks\":[{\"kind\":\"key_major\",\"fifths\":-2") != NULL);
        free(kl_xml);
        free(kl_json);

        /* Invalid notation locks are rejected with INVALID_ARGUMENT and no session. */
        MTS_UserLock bad = key_lock;
        MTS_Session *bad_sess = NULL;
        bad.int_value = 8; /* fifths out of -7..=7 */
        ASSERT_EQ_I32(
            mts_session_from_events(engine, notes, 16u, &pedal, 1u, &bad, 1u, NULL, &bad_sess),
            MTS_STATUS_INVALID_ARGUMENT
        );
        ASSERT_TRUE(bad_sess == NULL);
        bad = key_lock;
        bad.kind = MTS_LOCK_CLEF_BASS;
        bad.int_value = 3; /* staff must be 1 or 2 */
        ASSERT_EQ_I32(
            mts_session_from_events(engine, notes, 16u, &pedal, 1u, &bad, 1u, NULL, &bad_sess),
            MTS_STATUS_INVALID_ARGUMENT
        );
        ASSERT_TRUE(bad_sess == NULL);
        bad = key_lock;
        bad.has_int_value = 0; /* notation locks need an int value */
        ASSERT_EQ_I32(
            mts_session_from_events(engine, notes, 16u, &pedal, 1u, &bad, 1u, NULL, &bad_sess),
            MTS_STATUS_INVALID_ARGUMENT
        );
        ASSERT_TRUE(bad_sess == NULL);
    }

    mts_engine_destroy(engine);
    printf("c_abi_smoke: all checks passed.\n");
    return 0;
}
