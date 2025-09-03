CC = gcc
CFLAGS = -Wall -O2 -lm
TARGETS = test_1_gemm test_2_gemm test_3_gemm test_4_conv test_5_conv test_6_conv \
          test_10_gelu test_11_gelu test_12_gelu test_13_layernorm test_14_layernorm test_15_layernorm \
          test_16_conv test_17_attention test_18_gelu test_19_gemm test_20_layernorm

.PHONY: all clean

all: $(TARGETS)

# GEMM算子
test_1_gemm: test_1_gemm.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_2_gemm: test_2_gemm.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_3_gemm: test_3_gemm.c
	$(CC) -Wall -O2 -o $@ $< -lm

# 卷积算子
test_4_conv: test_4_conv.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_5_conv: test_5_conv.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_6_conv: test_6_conv.c
	$(CC) -Wall -O2 -o $@ $< -lm

# GELU激活函数
test_10_gelu: test_10_gelu.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_11_gelu: test_11_gelu.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_12_gelu: test_12_gelu.c
	$(CC) -Wall -O2 -o $@ $< -lm

# LayerNorm算子
test_13_layernorm: test_13_layernorm.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_14_layernorm: test_14_layernorm.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_15_layernorm: test_15_layernorm.c
	$(CC) -Wall -O2 -o $@ $< -lm

# 新增测试文件
test_16_conv: test_16_conv.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_17_attention: test_17_attention.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_18_gelu: test_18_gelu.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_19_gemm: test_19_gemm.c
	$(CC) -Wall -O2 -o $@ $< -lm

test_20_layernorm: test_20_layernorm.c
	$(CC) -Wall -O2 -o $@ $< -lm

# 运行所有测试
test: all
	@echo "运行所有测试..."
	@echo "=========================================="
	@echo "测试GEMM算子..."
	./test_1_gemm
	@echo "------------------------------------------"
	./test_2_gemm
	@echo "------------------------------------------"
	./test_3_gemm
	@echo "=========================================="
	@echo "测试卷积算子..."
	./test_4_conv
	@echo "------------------------------------------"
	./test_5_conv
	@echo "------------------------------------------"
	./test_6_conv
	@echo "------------------------------------------"
	./test_16_conv
	@echo "=========================================="
	@echo "测试GELU激活函数..."
	./test_10_gelu
	@echo "------------------------------------------"
	./test_11_gelu
	@echo "------------------------------------------"
	./test_12_gelu
	@echo "------------------------------------------"
	./test_18_gelu
	@echo "=========================================="
	@echo "测试LayerNorm算子..."
	./test_13_layernorm
	@echo "------------------------------------------"
	./test_14_layernorm
	@echo "------------------------------------------"
	./test_15_layernorm
	@echo "------------------------------------------"
	./test_20_layernorm
	@echo "=========================================="
	@echo "测试注意力机制..."
	./test_17_attention
	@echo "------------------------------------------"
	@echo "测试额外GEMM..."
	./test_19_gemm
	@echo "=========================================="
	@echo "所有测试完成！"

clean:
	rm -f $(TARGETS)
	rm -f *.o

# 单独运行特定测试
run_gemm: test_1_gemm test_2_gemm test_3_gemm test_19_gemm
	@echo "运行GEMM算子测试..."
	./test_1_gemm
	./test_2_gemm
	./test_3_gemm
	./test_19_gemm

run_conv: test_4_conv test_5_conv test_6_conv test_16_conv
	@echo "运行卷积算子测试..."
	./test_4_conv
	./test_5_conv
	./test_6_conv
	./test_16_conv

run_gelu: test_10_gelu test_11_gelu test_12_gelu test_18_gelu
	@echo "运行GELU激活函数测试..."
	./test_10_gelu
	./test_11_gelu
	./test_12_gelu
	./test_18_gelu

run_layernorm: test_13_layernorm test_14_layernorm test_15_layernorm test_20_layernorm
	@echo "运行LayerNorm算子测试..."
	./test_13_layernorm
	./test_14_layernorm
	./test_15_layernorm
	./test_20_layernorm

run_attention: test_17_attention
	@echo "运行注意力机制测试..."
	./test_17_attention
