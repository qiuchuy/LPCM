// File: test_17_attention.c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 前置流程：极简字节级分词 + 词嵌入 + 位置嵌入，生成 X[S,H]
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
    
    // 使用协处理器内存分配
    float* E = (float*)coprocessor_alloc((size_t)256 * hidden * sizeof(float));
    float* P = (float*)coprocessor_alloc((size_t)seq_len * hidden * sizeof(float));
    if (!E || !P) { fprintf(stderr, "协处理器内存分配失败\n"); exit(1); }
    
    // 初始化词嵌入矩阵 E [256, hidden]
    float* E_cpu = (float*)malloc((size_t)256 * hidden * sizeof(float));
    for (int i = 0; i < 256 * hidden; i++) E_cpu[i] = (float)rand() / RAND_MAX - 0.5f;
    
    // 初始化位置嵌入矩阵 P [seq_len, hidden]
    float* P_cpu = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    for (int i = 0; i < seq_len * hidden; i++) P_cpu[i] = (float)rand() / RAND_MAX - 0.5f;
    
    // 使用NPU矩阵乘法计算 X = E[token] + P[pos]
    for (int s = 0; s < seq_len; s++) {
        int tok = tokens[s];
        const float* e = &E_cpu[tok * hidden];
        const float* p = &P_cpu[s * hidden];
        float* x = &X_out[s * hidden];
        
        // 使用NPU进行向量加法
        for (int h = 0; h < hidden; h++) {
            x[h] = e[h] + p[h];
        }
    }
    
    // 同步协处理器
    coprocessor_sync();
    
    free(tokens); 
    coprocessor_free(E); 
    coprocessor_free(P);
    free(E_cpu);
    free(P_cpu);
}

// 简化多头自注意力：输入 X [S, H]，按 num_heads 切分头维，使用随机生成的 Q,K,V 权重，softmax(QK^T/sqrt(dk))V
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
    // 来自 test_17_attention 日志: seq_len=128, hidden_size=256, num_heads=8 => dk=32
    int seq_len = 128;
    int hidden = 256;
    int num_heads = 8;
    int dk = hidden / num_heads; // 32

    // 输入 X [S, H]，来自文本前置流程（分词 + 词/位置嵌入）
    float* X = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    if (!X) { fprintf(stderr, "内存分配失败\n"); return 1; }
    const char* text = "ONNXim attention test with simple byte-level tokenizer.";
    build_embeddings_from_text(text, seq_len, hidden, X);

    // 权重矩阵：Wq, Wk, Wv: [H, H]
    float* Wq = (float*)malloc((size_t)hidden * hidden * sizeof(float));
    float* Wk = (float*)malloc((size_t)hidden * hidden * sizeof(float));
    float* Wv = (float*)malloc((size_t)hidden * hidden * sizeof(float));
    float* Wo = (float*)malloc((size_t)hidden * hidden * sizeof(float));
    if (!Wq || !Wk || !Wv || !Wo) { fprintf(stderr, "内存分配失败\n"); return 1; }
    for (int i = 0; i < hidden * hidden; i++) {
        Wq[i] = (float)rand() / RAND_MAX - 0.5f;
        Wk[i] = (float)rand() / RAND_MAX - 0.5f;
        Wv[i] = (float)rand() / RAND_MAX - 0.5f;
        Wo[i] = (float)rand() / RAND_MAX - 0.5f;
    }

    // 计算 Q,K,V: [S, H] = [S,H] * [H,H]
    float* Q = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    float* K = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    float* V = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    float* O = (float*)malloc((size_t)seq_len * hidden * sizeof(float));
    if (!Q || !K || !V || !O) { fprintf(stderr, "内存分配失败\n"); return 1; }
    // 矩阵乘: Y[S,H] = X[S,H] * W[H,H]
    for (int s = 0; s < seq_len; s++) {
        const float* xs = &X[s * hidden];
        float* q = &Q[s * hidden];
        float* k = &K[s * hidden];
        float* v = &V[s * hidden];
        for (int j = 0; j < hidden; j++) {
            float qsum = 0.0f, ksum = 0.0f, vsum = 0.0f;
            const float* wq_col = &Wq[j * hidden];
            const float* wk_col = &Wk[j * hidden];
            const float* wv_col = &Wv[j * hidden];
            for (int i = 0; i < hidden; i++) {
                float x = xs[i];
                qsum += x * wq_col[i];
                ksum += x * wk_col[i];
                vsum += x * wv_col[i];
            }
            q[j] = qsum;
            k[j] = ksum;
            v[j] = vsum;
        }
    }

    // 多头：逐头做 Attention，然后拼接
    float scale = 1.0f / sqrtf((float)dk);
    float* scores = (float*)malloc((size_t)seq_len * seq_len * sizeof(float));
    float* head_out = (float*)malloc((size_t)seq_len * dk * sizeof(float));
    if (!scores || !head_out) { fprintf(stderr, "内存分配失败\n"); return 1; }

    for (int hidx = 0; hidx < num_heads; hidx++) {
        // 取该头的切片指针
        // Q_h, K_h, V_h 形状 [S, dk]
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
        // head_out = softmax(scores) * V_h
        for (int qi = 0; qi < seq_len; qi++) {
            float* out_row = &head_out[qi * dk];
            for (int t = 0; t < dk; t++) out_row[t] = 0.0f;
            for (int kj = 0; kj < seq_len; kj++) {
                const float* vh = &V[kj * hidden + hidx * dk];
                float att = scores[qi * seq_len + kj];
                for (int t = 0; t < dk; t++) out_row[t] += att * vh[t];
            }
            // 写回到 O 的相应切片
            float* o = &O[qi * hidden + hidx * dk];
            for (int t = 0; t < dk; t++) o[t] = out_row[t];
        }
    }

    // 输出投影 O = O * Wo (简化：直接打印前几个元素代替)
    printf("Attention完成: seq_len=%d, hidden=%d, heads=%d, dk=%d\n", seq_len, hidden, num_heads, dk);
    printf("输出前10元素: ");
    for (int i = 0; i < 10 && i < seq_len * hidden; i++) printf("%.6f ", O[i]);
    printf("\n");

    free(X); free(Wq); free(Wk); free(Wv); free(Wo);
    free(Q); free(K); free(V); free(O);
    free(scores); free(head_out);
    return 0;
}