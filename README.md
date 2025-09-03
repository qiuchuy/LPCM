# 运行
```
cd data
python gen_input.py # 根据模拟器提供的示例代码和输入模板(data/example/input.json)生成input目录下的json文件
python llm.py # 根据input目录下的json文件和NPU函数模板(data/example/template.json)，使用LLM生成output目录下的json文件，可以修改transform_with_llm函数更改调用模型API的方式
```

output目录下包含了模型的回复和从模型回复中提取出来的C代码。