#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

static int tokenize_bytes(const char* text, int* tokens, int max_len) {
    int len = 0;
    for (const unsigned char* p = (const unsigned char*)text; *p && len < max_len; ++p) {
        tokens[len++] = (int)(*p); // 0..255
    }
    return len;
}

static void build_embeddings_from_text(const char* text, int seq_len, int hidden, float* X_out) {
    int* tokens = (int*)malloc((size_t)seq_len * sizeof(int));
    if (!tokens) { fprintf(stderr, "内存分配失败\n"); exit(1); }
    int tlen = tokenize_bytes(text, tokens, seq_len);
    for (int i = tlen; i < seq_len; i++) tokens[i] = 0; // pad
    
    float* E = coprocessor_alloc((size_t)256 * hidden * sizeof(float));
    float* P = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    if (!E || !P) { fprintf(stderr, "内存分配失败\n"); exit(1); }
    
    for (int i = 0; i < 256 * hidden; i++) E[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < seq_len * hidden; i++) P[i] = (float)rand() / RAND_MAX - 0.5f;
    
    // X = E[token] + P[pos]
    for (int s = 0; s < seq_len; s++) {
        int tok = tokens[s];
        const float* e = &E[tok * hidden];
        const float* p = &P[s * hidden];
        float* x = &X_out[s * hidden];
        for (int h = 0; h < hidden; h++) x[h] = e[h] + p[h];
    }
    
    free(tokens); 
    coprocessor_free(E); 
    coprocessor_free(P);
}

static void softmax(float* x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

int main() {
    int seq_len = 128;
    int hidden = 256;
    int num_heads = 8;
    int dk = hidden / num_heads; // 32

    float* X = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    if (!X) { fprintf(stderr, "内存分配失败\n"); return 1; }
    const char* text = "ONNXim attention test with simple byte-level tokenizer.";
    build_embeddings_from_text(text, seq_len, hidden, X);

    float* Wq = coprocessor_alloc((size_t)hidden * hidden * sizeof(float));
    float* Wk = coprocessor_alloc((size_t)hidden * hidden * sizeof(float));
    float* Wv = coprocessor_alloc((size_t)hidden * hidden * sizeof(float));
    float* Wo = coprocessor_alloc((size_t)hidden * hidden * sizeof(float));
    if (!Wq || !Wk || !Wv || !Wo) { fprintf(stderr, "内存分配失败\n"); return 1; }
    
    for (int i = 0; i < hidden * hidden; i++) {
        Wq[i] = (float)rand() / RAND_MAX - 0.5f;
        Wk[i] = (float)rand() / RAND_MAX - 0.5f;
        Wv[i] = (float)rand() / RAND_MAX - 0.5f;
        Wo[i] = (float)rand() / RAND_MAX - 0.5f;
    }

    float* Q = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    float* K = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    float* V = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    float* O = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    if (!Q || !K || !V || !O) { fprintf(stderr, "内存分配失败\n"); return 1; }
    
    // 使用NPU矩阵乘法计算 Q, K, V
    npu_dense_gemm(Q, X, Wq, seq_len, hidden, hidden);
    npu_dense_gemm(K, X, Wk, seq_len, hidden, hidden);
    npu_dense_gemm(V, X, Wv, seq_len, hidden, hidden);
    coprocessor_sync();

    float scale = 1.0f / sqrtf((float)dk);
    float* scores = coprocessor_alloc((size_t)seq_len * seq_len * sizeof(float));
    float* head_out = coprocessor_alloc((size_t)seq_len * dk * sizeof(float));
    if (!scores || !head_out) { fprintf(stderr, "内存分配失败\n"); return 1; }

    for (int hidx = 0; hidx < num_heads; hidx++) {
        for (int qi = 0; qi < seq_len; qi++) {
            const float* qh = &Q[qi * hidden + hidx * dk];
            float* scores_row = &scores[qi * seq_len];
            for (int kj = 0; kj < seq_len; kj++) {
                const float* kh = &K[kj * hidden + hidx * dk];
                float dot = 0.0f;
                for (int t = 0; t < dk; t++) dot += qh[t] * kh[t];
                scores_row[kj] = dot * scale;
            }
            softmax(scores_row, seq_len);
        }
        
        for (int qi = 0; qi < seq_len; qi++) {
            float* out_row = &head_out[qi * dk];
            for (int t = 0; t < dk; t++) out_row[t] = 0.0f;
            for (int kj = 0; kj < seq_len; kj++) {
                const float* vh = &V[kj * hidden + hidx * dk];
                float att = scores[qi * seq_len + kj];
                for (int t = 0; t < dk; t++) out_row[t] += att * vh[t];
            }
            float* o = &O[qi * hidden + hidx * dk];
            for (int t = 0; t < dk; t++) o[t] = out_row[t];
        }
    }

    // 输出投影使用NPU矩阵乘法
    float* temp_O = coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    npu_dense_gemm(temp_O, O, Wo, seq_len, hidden, hidden);
    coprocessor_sync();
    
    // 复制结果回O
    for (int i = 0; i < seq_len * hidden; i++) O[i] = temp_O[i];

    printf("Attention完成: seq_len=%d, hidden=%d, heads=%d, dk=%d\n", seq_len, hidden, num_heads, dk);
    printf("输出前10元素: ");
    for (int i = 0; i < 10 && i < seq_len * hidden; i++) printf("%.6f ", O[i]);
    printf("\n");

    coprocessor_free(X); coprocessor_free(Wq); coprocessor_free(Wk); coprocessor_free(Wv); coprocessor_free(Wo);
    coprocessor_free(Q); coprocessor_free(K); coprocessor_free(V); coprocessor_free(O);
    coprocessor_free(scores); coprocessor_free(head_out); coprocessor_free(temp_O);
    return 0;
}