/**
 * Мост llama.cpp <-> Java для Qwen 2.5 (GGUF) на arm64-v8a.
 *
 * v9: GBNF-ГРАММАТИКА ОТВЕТА (stalker_response.gbnf). Java передаёт текст
 * грамматики в nativeGenerate ПЯТЫМ параметром (jstring jGrammarStr);
 * пустая строка/null — грамматика не применяется. Сэмплер грамматики
 * (llama_sampler_init_grammar) стоит ПЕРВЫМ в цепочке — до top_k/penalties/
 * top_p/temp/dist — и отсекает токены, нарушающие формат ответа.
 * EOG разрешён грамматикой автоматически, когда корень root закрыт.
 *
 * ДВА варианта API (выбор флагом сборки JNI_API_MASTER, см. CMakeLists.txt):
 *  - по умолчанию: тег b13435 — llama_batch_ext_* + llama_process(ctx, TYPE_DECODE, batch);
 *  - JNI_API_MASTER=1: свежий master — llama_batch (стековый буфер) + llama_decode().
 *
 * УСКОРЕНИЕ: KleidiAI (GGML_CPU_KLEIDIAI=ON) включается на уровне сборки llama.cpp —
 * ядра матмулий для Q4_0/Q8_0 подставляются самим ggml-cpu; обёртка их не трогает.
 * Настройки контекста (FA, KV Q8_0, потоки decode/prefill) — в nativeInit ниже.
 *
 * Java-сторона (см. data/llm/GemmaEngine.kt):
 *   private external fun nativeInit(modelPath: String, contextSize: Int, nThreads: Int,
 *                                   temperature: Float, topP: Float): Long
 *   private external fun nativeGenerate(handle: Long, prompt: String, maxTokens: Int, stop: String): Int
 *   private external fun nativeCancel(handle: Long)
 *   private external fun nativeFree(handle: Long)
 *   private external fun nativeSetRepeatPenalty(handle: Long, penalty: Float)          // v6
 *   private external fun nativeSetTemperatureTopP(handle: Long, temp: Float, topP: Float) // v7
 *   private fun onToken(handle: Long, piece: String)   // колбэк из C++
 *   private fun onDone(handle: Long)                    // конец генерации
 *   private fun onError(handle: Long, message: String)  // ошибка
 */
#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "gemma_jni"
#define JNI_BUILD_VERSION 9   // 9 = dual-API + GBNF-грамматика в nativeGenerate (5-й параметр)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

constexpr int kPrefillChunk = 512;  // токенов за один llama_process при префилле
constexpr int kPieceBuf = 512;      // буфер текста одного токена

struct Engine {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_sampler *sampler = nullptr;
    llama_batch_ext *batch = nullptr;
    std::atomic<bool> cancel{false};
    int n_threads = 4;          // decode: только быстрые ядра (LITTLE тормозят синхронизацию)
    int n_threads_batch = 6;    // prefill: весь бюджет производительных ядер
    float temperature = 0.75f;
    float top_p = 0.9f;
    float repeat_penalty = 1.0f;  // v6: штраф за повторы, ставится из Java до генерации
    // v9: true, когда текущая цепочка сэмплеров построена С grammar-сэмплером.
    // Генерации без грамматики (служебные) сбрасывают её на buildSamplerChain.
    bool has_grammar_chain = false;
    // v4: токены промпта, чей KV-кэш УЖЕ лежит в контексте (позиции [0, size)).
    // Позволяет следующему ходу пересчитывать только изменившийся хвост.
    std::vector<llama_token> cached_prompt;
};

JavaVM *g_vm = nullptr;
jclass g_engine_class = nullptr;

jint JNI_OnLoad(JavaVM *vm, void *) {
    g_vm = vm;
    return JNI_VERSION_1_6;
}

void engine_class_ref(JNIEnv *env) {
    if (g_engine_class == nullptr) {
        jclass local = env->FindClass("com/example/myapp/data/llm/GemmaEngine");
        if (local != nullptr) {
            g_engine_class = (jclass) env->NewGlobalRef(local);
            env->DeleteLocalRef(local);
        }
    }
}

void call_void(JNIEnv *env, jobject engine, const char *method, const char *sig, ...) {
    if (g_engine_class == nullptr || env == nullptr) return;
    jmethodID mid = env->GetMethodID(g_engine_class, method, sig);
    if (mid == nullptr) return;
    va_list args;
    va_start(args, sig);
    env->CallVoidMethodV(engine, mid, args);
    va_end(args);
}

std::string to_string(JNIEnv *env, jstring s) {
    if (s == nullptr) return {};
    const char *chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

/**
 * Строгая конвертация UTF-8 -> UTF-16.
 *
 * env->NewStringUTF требует Modified UTF-8 и НЕ умеет 4-байтовые
 * последовательности (символы выше U+FFFF): ART декодирует их в мусор,
 * и сбой каскадом ломает соседние символы (симптом: «битая каша» в стриме).
 * Поэтому текст токенов переводим в UTF-16 сами и создаём строку
 * через env->NewString. Некорректные байты -> U+FFFD.
 *
 * Вектор, а не basic_string<jchar>: нестандартная специализация
 * char_traits<unsigned short> удалена в LLVM 19 (предупреждение NDK r27).
 */
std::vector<jchar> utf8_to_utf16(const std::string &s) {
    std::vector<jchar> out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = (unsigned char) s[i];
        uint32_t cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1Fu; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0Fu; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07u; len = 4; }
        else { cp = 0xFFFDu; len = 1; }
        if (i + (size_t) len > n) { cp = 0xFFFDu; len = 1; }
        else {
            for (int k = 1; k < len; ++k) {
                const unsigned char cc = (unsigned char) s[i + (size_t) k];
                if ((cc & 0xC0) != 0x80) { cp = 0xFFFDu; len = k > 1 ? k : 1; break; }
                cp = (cp << 6) | (uint32_t) (cc & 0x3Fu);
            }
        }
        i += (size_t) len;
        if (cp > 0x10FFFFu) cp = 0xFFFDu;  // за пределами Unicode -> заменяющий символ
        if (cp >= 0x10000u) {
            cp -= 0x10000u;
            out.push_back((jchar) (0xD800u | (cp >> 10)));
            out.push_back((jchar) (0xDC00u | (cp & 0x3FFu)));
        } else {
            out.push_back((jchar) cp);
        }
    }
    return out;
}

void emit_token(JNIEnv *env, jobject engine, jlong handle, const std::string &piece) {
    if (piece.empty()) return;
    const std::vector<jchar> utf16 = utf8_to_utf16(piece);
    if (utf16.empty()) return;
    jstring jpiece = env->NewString(utf16.data(), (jsize) utf16.size());
    if (jpiece == nullptr) return;
    call_void(env, engine, "onToken", "(JLjava/lang/String;)V", handle, jpiece);
    env->DeleteLocalRef(jpiece);
}

void emit_done(JNIEnv *env, jobject engine, jlong handle) {
    call_void(env, engine, "onDone", "(J)V", handle);
}

void emit_error(JNIEnv *env, jobject engine, jlong handle, const std::string &msg) {
    LOGE("%s", msg.c_str());
    const std::vector<jchar> utf16 = utf8_to_utf16(msg);
    jstring jmsg = env->NewString(utf16.data(), (jsize) utf16.size());
    if (jmsg != nullptr) {
        call_void(env, engine, "onError", "(JLjava/lang/String;)V", handle, jmsg);
        env->DeleteLocalRef(jmsg);
    }
}

Engine *engine_of(jlong handle) {
    return reinterpret_cast<Engine *>(static_cast<intptr_t>(handle));
}

/** Сколько байтов в хвосте строки образуют НЕзавершённую UTF-8 последовательность. */
size_t utf8_incomplete_tail(const std::string &s) {
    int i = (int) s.size() - 1;
    while (i >= 0 && ((unsigned char) s[i] & 0xC0) == 0x80) --i;
    if (i < 0) return 0;
    const unsigned char c = (unsigned char) s[i];
    int need = 0;
    if ((c & 0xE0) == 0xC0) need = 1;
    else if ((c & 0xF0) == 0xE0) need = 2;
    else if ((c & 0xF8) == 0xF0) need = 3;
    if (need == 0) return 0;
    const int have = (int) s.size() - 1 - i;
    return have < need ? (size_t) have + 1 : 0;
}

/** Чанк токенов [from, from+count) на последовательные позиции, logits — на последнем. */
#ifdef JNI_API_MASTER
// Свежий master: deprecated llama_batch_init/free ломаются на Android memory-
// tagging (SIGABRT в llama_batch_free). Собираем llama_batch ВРУЧНУЮ в своих
// буферах — структура plain C, free не нужен.
// Поля llama_batch (master): n_seq_id — int32_t* (СЧЁТЧИК seq на токен),
// seq_id — llama_seq_id** (массив указателей на значения).
static llama_seq_id g_seq0 = 0;

struct BatchBuf {
    std::vector<llama_token> tok;
    std::vector<llama_pos> pos;
    std::vector<int32_t> n_seq;
    std::vector<llama_seq_id *> seq;
    std::vector<int8_t> logits;
};

static llama_batch fill_batch(BatchBuf &b, const std::vector<llama_token> &tokens,
                              int from, int count, bool logits_last) {
    b.tok.resize(count);
    b.pos.resize(count);
    b.n_seq.assign(count, 1);
    b.seq.resize(count, &g_seq0);
    b.logits.resize(count);
    for (int j = 0; j < count; ++j) {
        b.tok[j] = tokens[from + j];
        b.pos[j] = (llama_pos) (from + j);
        b.logits[j] = (logits_last && j == count - 1) ? 1 : 0;
    }
    llama_batch out{};
    out.n_tokens = count;
    out.token = b.tok.data();
    out.pos = b.pos.data();
    out.n_seq_id = b.n_seq.data();
    out.seq_id = b.seq.data();
    out.logits = b.logits.data();
    return out;
}

static llama_batch fill_one(BatchBuf &b, llama_token tok, llama_pos pos) {
    b.tok.assign(1, tok);
    b.pos.assign(1, pos);
    b.n_seq.assign(1, 1);
    b.seq.assign(1, &g_seq0);
    b.logits.assign(1, 1);
    llama_batch out{};
    out.n_tokens = 1;
    out.token = b.tok.data();
    out.pos = b.pos.data();
    out.n_seq_id = b.n_seq.data();
    out.seq_id = b.seq.data();
    out.logits = b.logits.data();
    return out;
}
#else
/** Чанк токенов [from, from+count) на последовательные позиции, logits — на последнем. */
void batch_add_chunk(llama_batch_ext *batch, const std::vector<llama_token> &tokens,
                     int from, int count) {
    llama_batch_ext_clear(batch);
    std::vector<llama_pos> positions(count);
    for (int j = 0; j < count; ++j) {
        positions[j] = (llama_pos) (from + j);
        const int idx = llama_batch_ext_add_token(batch, 0, tokens[from + j]);
        llama_batch_ext_set_pos(batch, idx, &positions[j]);
    }
    llama_batch_ext_set_output_logits(batch, count - 1, true);
}

/** Один токен на позиции pos с логитами (инкрементальная генерация). */
void batch_add_one(llama_batch_ext *batch, llama_token tok, llama_pos pos) {
    llama_batch_ext_clear(batch);
    const int idx = llama_batch_ext_add_token(batch, 0, tok);
    llama_batch_ext_set_pos(batch, idx, &pos);
    llama_batch_ext_set_output_logits(batch, idx, true);
}
#endif

} // namespace

/**
 * Цепочка сэмплеров. ВАЖНО (llama.h b13435): llama_sampler_init_penalties принимает
 * ПЯТЬ аргументов — первым n_vocab (размер словаря модели), потом penalty_last_n,
 * penalty_repeat, penalty_freq, penalty_present. Частая ошибка — забыть n_vocab.
 * Определена ДО nativeInit: C++ требует объявления до использования.
 */
llama_sampler *buildSamplerChain(Engine *e) {
    const int32_t n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(e->model));
    llama_sampler *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            n_vocab,
            /* penalty_last_n = */ 64,
            /* penalty_repeat = */ e->repeat_penalty,
            /* penalty_freq = */ 0.0f,
            /* penalty_present = */ 0.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(e->top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(e->temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    return chain;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeInit(
        JNIEnv *env, jobject, jstring jmodel_path, jint context_size, jint n_threads,
        jfloat temperature, jfloat top_p) {

    const std::string model_path = to_string(env, jmodel_path);
    if (model_path.empty()) {
        LOGE("nativeInit: пустой путь к модели");
        return 0;
    }

    // Кэшируем класс GemmaEngine для колбэков сразу: в nativeGenerate env
    // может быть уже другим потоком, надёжнее сделать это один раз здесь.
    engine_class_ref(env);
    LOGI("nativeInit: старт (build v%d), модель=%s, ctx=%d, threads=%d",
         JNI_BUILD_VERSION, model_path.c_str(), (int) context_size, (int) n_threads);

    // Логи llama.cpp — только ошибки, в logcat.
    llama_log_set([](enum ggml_log_level level, const char *text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "%s", text);
        }
    }, nullptr);

    llama_backend_init();

    Engine *e = new Engine();
    // ПОТОКИ: переданное из Kotlin значение — это бюджет производительных ядер
    // для ПРЕФИЛЛА (n_threads_batch). Декод (генерация) на ARM нельзя гонять по
    // всем ядрам: LITTLE-ядра отстают и тормозят синхронизацию больших на каждом
    // ggml_graph_compute — поэтому decode жёстко ограничен 4 потоками.
    e->n_threads = n_threads > 0 ? std::min((int) n_threads, 4) : 4;          // decode
    e->n_threads_batch = n_threads > 0 ? (int) n_threads : 6;                 // prefill
    e->temperature = temperature > 0.0f ? (float) temperature : 0.75f;
    e->top_p = (top_p > 0.0f && top_p <= 1.0f) ? (float) top_p : 0.9f;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // только CPU
#ifndef JNI_API_MASTER
    // b13435: mmap/mlock настраиваются явно (mmap — быстрее старт, меньше
    // пиковая RAM; mlock на Android запрещён нашему UID). На master эти поля
    // УДАЛЕНЫ из llama_model_params — mmap включён там по умолчанию.
    mparams.use_mmap = true;
    mparams.use_mlock = false;
#endif
    e->model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (e->model == nullptr) {
        LOGE("nativeInit: не удалось загрузить модель: %s", model_path.c_str());
        delete e;
        llama_backend_free();
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) std::max(512, (int) context_size);
    // Батчинг: 512 токенов за один llama_process — системный промпт и история
    // прочитываются за несколько вызовов (n_ubatch = n_batch: без разбиения).
    cparams.n_batch = (uint32_t) kPrefillChunk;
    cparams.n_ubatch = (uint32_t) kPrefillChunk;
    // Раздельные потоки: префилл на всём бюджете ядер, декод на быстрых.
    cparams.n_threads = (int32_t) e->n_threads;
    cparams.n_threads_batch = (int32_t) e->n_threads_batch;
    // Flash Attention: меньше памяти на внимание и быстрее длинный контекст.
    // master: поле flash_attn заменено на enum flash_attn_type; b13435: bool.
    // Если бэкенд не поддерживает — llama.cpp сам откатится с warning'ом.
#ifdef JNI_API_MASTER
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
#else
    cparams.flash_attn = true;
#endif
    // Квантование KV-кэша Q8_0: вдвое меньше трафика RAM против F16 — на
    // телефоне узкое место именно пропускная способность памяти; качество
    // 3B-модели на Q8_0 KV деградирует незначительно.
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    e->ctx = llama_init_from_model(e->model, cparams);
    if (e->ctx == nullptr) {
        LOGE("nativeInit: не удалось создать контекст");
        llama_model_free(e->model);
        delete e;
        llama_backend_free();
        return 0;
    }

    // top_k -> repeat_penalty -> top_p -> temp -> dist
    e->sampler = buildSamplerChain(e);

#ifndef JNI_API_MASTER
    e->batch = llama_batch_ext_init(e->ctx);
#endif

    LOGI("nativeInit ok: ctx=%u threads(dec)=%d threads(prefill)=%d batch=%u fa=on kv=Q8_0 temp=%.2f top_p=%.2f rep_pen=%.2f",
         (unsigned) cparams.n_ctx, e->n_threads, e->n_threads_batch,
         (unsigned) cparams.n_batch, e->temperature, e->top_p, e->repeat_penalty);
    return (jlong) (intptr_t) e;
}

/**
 * v6: повторный штраф за повторы ставится ДО генерации (после nativeInit).
 * Перестраиваем цепочку сэмплеров: штрафы должны идти до top_p/temp/dist.
 * Старая .so этого символа не имеет — Kotlin-сторона гасит UnsatisfiedLinkError.
 */
extern "C" JNIEXPORT void JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeSetRepeatPenalty(
        JNIEnv *, jobject, jlong handle, jfloat penalty) {
    Engine *e = engine_of(handle);
    if (e == nullptr || e->model == nullptr || e->ctx == nullptr) return;
    e->repeat_penalty = (penalty >= 1.0f && penalty <= 2.0f) ? (float) penalty : 1.1f;
    if (e->sampler) {
        llama_sampler_free(e->sampler);
    }
    e->sampler = buildSamplerChain(e);
    LOGI("nativeSetRepeatPenalty: %.2f", e->repeat_penalty);
}

/**
 * v7: температура и top_p ставятся ДО генерации (после nativeInit) — так
 * пересказ хроники работает на temp 0.4, а игровой ход на 0.7, без
 * перезагрузки модели. Перестраиваем цепочку сэмплеров: top_p/temp держат
 * копию значения на момент построения. Старая .so этого символа не имеет —
 * Kotlin-сторона гасит UnsatisfiedLinkError через runCatching.
 */
extern "C" JNIEXPORT void JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeSetTemperatureTopP(
        JNIEnv *, jobject, jlong handle, jfloat temperature, jfloat top_p) {
    Engine *e = engine_of(handle);
    if (e == nullptr || e->model == nullptr || e->ctx == nullptr) return;
    if (temperature > 0.0f) e->temperature = (float) temperature;
    if (top_p > 0.0f && top_p <= 1.0f) e->top_p = (float) top_p;
    if (e->sampler) {
        llama_sampler_free(e->sampler);
    }
    e->sampler = buildSamplerChain(e);
    LOGI("nativeSetTemperatureTopP: temp=%.2f top_p=%.2f", e->temperature, e->top_p);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeGenerate(
        JNIEnv *env, jobject engine, jlong handle, jstring jprompt, jint max_tokens,
        jstring jstop, jstring jGrammarStr) {

    Engine *e = engine_of(handle);
    // batch: в ветке b13435 создаётся в nativeInit; в master-ветке батчи
    // собираются на каждый вызов (llama_batch_init/free), поле там всегда null —
    // его не проверяем, иначе генерация вечно падает «Движок не инициализирован».
#ifndef JNI_API_MASTER
    if (e == nullptr || e->model == nullptr || e->ctx == nullptr || e->batch == nullptr) {
#else
    if (e == nullptr || e->model == nullptr || e->ctx == nullptr) {
#endif
        emit_error(env, engine, handle, "Движок не инициализирован");
        return -1;
    }

    const std::string prompt = to_string(env, jprompt);
    const std::string stop = to_string(env, jstop);
    // v9: грамматика формата ответа; null/пустая строка = обычная выборка.
    const std::string grammar = jGrammarStr ? to_string(env, jGrammarStr) : std::string();
    e->cancel = false;

    // КРИТИЧНО: без этого g_engine_class == nullptr и ВСЕ колбэки (onToken/onDone/
    // onError) молча теряются — Java-сторона вечно ждёт первый токен.
    engine_class_ref(env);

    const llama_vocab *vocab = llama_model_get_vocab(e->model);
    const int n_ctx = (int) llama_n_ctx(e->ctx);

    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                                   nullptr, 0, false, true);
    if (n_prompt <= 0) {
        emit_error(env, engine, handle, "Пустой промпт");
        return -1;
    }
    if (n_prompt + 16 >= n_ctx) {
        emit_error(env, engine, handle,
                   "Промпт (" + std::to_string(n_prompt) + " ток.) не помещается в контекст " +
                   std::to_string(n_ctx));
        return -1;
    }

    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                       prompt_tokens.data(), n_prompt, false, true) < 0) {
        emit_error(env, engine, handle, "Не удалось токенизировать промпт");
        return -1;
    }

    // v4: ПОВТОРНОЕ ИСПОЛЬЗОВАНИЕ КЭША ПРОМПТА.
    // Новый промпт сравниваем с [e->cached_prompt]: общую голову пересчитывать не нужно —
    // её KV-кэш уже в контексте. Ход игрока меняет только ХВОСТ промпта (состояние,
    // последние ходы), системные правила остаются теми же — работает ускорение в разы.
    size_t reuse = 0;
    const size_t common = std::min(e->cached_prompt.size(), prompt_tokens.size());
    while (reuse < common && e->cached_prompt[reuse] == prompt_tokens[reuse]) ++reuse;
    if (reuse == prompt_tokens.size() && e->cached_prompt.size() > prompt_tokens.size()) {
        reuse = prompt_tokens.size();  // новый промпт — префикс старого
    }
    if (reuse > 0 && reuse >= e->cached_prompt.size()) {
        // Новый промпт длиннее и полностью продолжает старый.
        reuse = e->cached_prompt.size();
    }
    if (reuse == prompt_tokens.size() && e->cached_prompt.size() == prompt_tokens.size()) {
        // Идентичный промпт (перегенерация): срезаем хвост, чтобы модель
        // предсказала ответ заново, а не продолжала старый.
        reuse = prompt_tokens.size() > 8 ? prompt_tokens.size() - 8 : 0;
    }
    if (reuse == 0) {
        // Общего префикса нет — чистим контекст целиком.
        llama_memory_t mem = llama_get_memory(e->ctx);
        llama_memory_seq_rm(mem, 0, -1, -1);
    } else if (reuse < e->cached_prompt.size()) {
        // Отрезаем от контекста позиции >= reuse (они принадлежат другому промпту
        // или прошлому ответу).
        llama_memory_t mem = llama_get_memory(e->ctx);
        llama_memory_seq_rm(mem, 0, (llama_pos) reuse, -1);
    }
    const int n_past_start = (int) reuse;

    // v9: ГРАММАТИКА ОТВЕТА. Собираем цепочку заново с grammar-сэмплером ПЕРВЫМ
    // (до top_k/penalties/top_p/temp/dist): он отсекает токены, нарушающие формат,
    // до применения сэмплирования. EOG разрешён, когда правило root закрыто.
    // Грамматика — на один вызов генерации: пересобираем цепочку каждый ход,
    // если строка изменилась (кэш llama_grammar внутри пересоздаётся).
    if (!grammar.empty()) {
        const llama_vocab *gvocab = llama_model_get_vocab(e->model);
        llama_sampler *g = llama_sampler_init_grammar(gvocab, grammar.c_str(), "root");
        if (g != nullptr) {
            if (e->sampler) {
                llama_sampler_free(e->sampler);
            }
            llama_sampler *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, g);  // грамматика ПЕРВОЙ
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(
                    (int32_t) llama_vocab_n_tokens(gvocab),
                    /* penalty_last_n = */ 64,
                    /* penalty_repeat = */ e->repeat_penalty,
                    /* penalty_freq = */ 0.0f,
                    /* penalty_present = */ 0.0f));
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(25));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(e->top_p, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(e->temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
            e->sampler = chain;
            e->has_grammar_chain = true;
            LOGI("grammar applied (%zu bytes)", grammar.size());
        } else {
            LOGE("grammar parse failed — работаем без грамматики");
        }
    } else if (e->has_grammar_chain) {
        // Прошлый ход шёл с грамматикой, этот без (служебная генерация) —
        // возвращаем обычную цепочку без grammar-сэмплера.
        e->sampler = buildSamplerChain(e);
        e->has_grammar_chain = false;
        LOGI("grammar cleared");
    }

    // Догружаем в контекст только новую часть промпта, чанками.
    // logits — на последнем токене промпта.
    int processed = n_past_start;
    for (int from = n_past_start; from < n_prompt; from += kPrefillChunk) {
        if (e->cancel) break;
        const int count = std::min(kPrefillChunk, n_prompt - from);
#ifdef JNI_API_MASTER
        {
            static BatchBuf buf;  // per-call буфер, вызовы сериализованы мьютексом
            llama_batch batch = fill_batch(buf, prompt_tokens, from, count, true);
            const int rc = llama_decode(e->ctx, batch);
            if (rc != 0) {
                e->cached_prompt.clear();
                emit_error(env, engine, handle,
                           "Ошибка обработки промпта (код " + std::to_string(rc) + ")");
                return rc;
            }
        }
#else
        batch_add_chunk(e->batch, prompt_tokens, from, count);
        const int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
        if (rc != 0) {
            e->cached_prompt.clear();  // кэш более недостоверен
            emit_error(env, engine, handle,
                       "Ошибка обработки промпта (код " + std::to_string(rc) + ")");
            return rc;
        }
#endif
        processed = from + count;
    }
    if (e->cancel) {
        if (processed >= n_prompt) {
            // Префилл успел завершиться — кэш достоверен.
            e->cached_prompt = prompt_tokens;
        } else {
            // v5-фикс: Stop посреди префилла. В контексте лежит лишь часть
            // позиций — запоминать полный промпт НЕЛЬЗЯ (следующий ход пропустил
            // бы необработанные токены). Чистим и кэш, и контекст целиком.
            e->cached_prompt.clear();
            llama_memory_t mem = llama_get_memory(e->ctx);
            llama_memory_seq_rm(mem, 0, -1, -1);
        }
        emit_done(env, engine, handle);
        return 0;
    }
    // Весь промпт обработан — запоминаем его как новый кэш-префикс.
    e->cached_prompt = prompt_tokens;
    LOGI("prompt cache: reuse=%d/%d ток. (пересчитали %d)", (int) reuse, n_prompt, n_prompt - (int) reuse);

    // Генерация: токен за токеном, стримим в Java; придерживаем обрезанные UTF-8
    // последовательности и возможное начало stop-строки.
    std::string pending;
    std::vector<char> piece_buf(kPieceBuf);

    auto flush = [&](bool final_flush) {
        size_t safe = pending.size();
        if (!final_flush) {
            const size_t hold = utf8_incomplete_tail(pending);
            safe -= std::min(hold, safe);
            if (!stop.empty()) {
                const size_t keep = std::min(stop.size() - 1, safe);
                safe -= keep;
            }
            // Не рвать многосимвольную последовательность на границе куска:
            // если pending[safe] — байт продолжения, граница режет символ
            // пополам (симптом: пары U+FFFD и потерянные буквы в стриме).
            while (safe > 0 && ((unsigned char) pending[safe] & 0xC0) == 0x80) --safe;
        }
        if (safe > 0) {
            emit_token(env, engine, handle, pending.substr(0, safe));
            pending.erase(0, safe);
        }
    };

    const int limit = max_tokens > 0 ? (int) max_tokens : 256;
    for (int n = 0; n < limit; ++n) {
        if (e->cancel) break;

        const llama_token id = llama_sampler_sample(e->sampler, e->ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        const int len = llama_token_to_piece(vocab, id, piece_buf.data(), kPieceBuf, 0, true);
        if (len < 0) {
            emit_error(env, engine, handle, "Не удалось декодировать токен");
            return -1;
        }
        pending.append(piece_buf.data(), (size_t) len);

        if (!stop.empty()) {
            const size_t at = pending.find(stop);
            if (at != std::string::npos) {
                size_t safe = at;
                const size_t hold = utf8_incomplete_tail(pending.substr(0, at));
                safe -= std::min(hold, safe);
                if (safe > 0) emit_token(env, engine, handle, pending.substr(0, safe));
                pending.clear();
                emit_done(env, engine, handle);
                return 0;
            }
        }

        const int n_used = (int) llama_memory_seq_pos_max(llama_get_memory(e->ctx), 0) + 1;
        if (n_used >= n_ctx) {
            flush(true);
            emit_done(env, engine, handle);
            return 0;
        }

        flush(false);
#ifdef JNI_API_MASTER
        {
            static BatchBuf one;  // per-call буфер, вызовы сериализованы мьютексом
            llama_batch batch = fill_one(one, id, (llama_pos) n_used);
            const int rc = llama_decode(e->ctx, batch);
            if (rc != 0) {
                emit_error(env, engine, handle,
                           "Ошибка генерации (код " + std::to_string(rc) + ")");
                return rc;
            }
        }
#else
        batch_add_one(e->batch, id, (llama_pos) n_used);
        const int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
        if (rc != 0) {
            emit_error(env, engine, handle,
                       "Ошибка генерации (код " + std::to_string(rc) + ")");
            return rc;
        }
#endif
    }

    flush(true);
    emit_done(env, engine, handle);
    return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeCancel(JNIEnv *, jobject, jlong handle) {
    if (Engine *e = engine_of(handle)) {
        e->cancel = true;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_myapp_data_llm_GemmaEngine_nativeFree(JNIEnv *, jobject, jlong handle) {
    Engine *e = engine_of(handle);
    if (e == nullptr) return;
    if (e->batch) {
#ifndef JNI_API_MASTER
        llama_batch_ext_free(e->batch);
#endif
        e->batch = nullptr;
    }
    if (e->sampler) {
        llama_sampler_free(e->sampler);
        e->sampler = nullptr;
    }
    if (e->ctx) {
        llama_free(e->ctx);
        e->ctx = nullptr;
    }
    if (e->model) {
        llama_model_free(e->model);
        e->model = nullptr;
    }
    delete e;
}
