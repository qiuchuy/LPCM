# CPU参考实现编译Makefile
CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c99 -lm
TARGET_DIR = cpu_reference
TARGETS = $(patsubst %.c,%,$(wildcard *_cpu_ref.c))

.PHONY: all clean

all: $(TARGETS)

%: %.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

test: all
	@echo "运行所有CPU参考测试..."
	@for target in $(TARGETS); do \
		echo "运行 $$target..."; \
		./$$target > $$target.output 2>&1 || echo "$$target 执行失败"; \
	done
