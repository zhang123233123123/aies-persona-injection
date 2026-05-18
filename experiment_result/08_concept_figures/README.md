# AIES Concept Figures

每张图的 prompt 在 `prompts/` 目录下，生成的图片存入 `output/`。

| 文件 | 图号 | 内容 | 建议放在论文哪里 |
|------|------|------|----------------|
| `fig1_overall_framework.md` | Fig 1 | 总体研究框架（五列流程） | Introduction / System Overview |
| `fig2_pipeline.md` | Fig 2 | 两阶段实验流程（LLM3→LLM4） | Method · Procedure |
| `fig3_llm2_annotation.md` | Fig 3 | 人工标注与 calibration set 构建 | Method · Measures |
| `fig4_study_design.md` | Fig 4 | 实验设计矩阵（3×3×4×100） | Method · Study Design |
| `fig5_scoring_dimensions.md` | Fig 5 | 五维度打分体系 + Anthropomorphism 子维度树 | Method · Dependent Variables |
| `fig6_persona_regression.md` | Fig 6 | Persona Regression 概念示意曲线（非真实数据） | Discussion / Abstract visual |
| `fig7_llm1_persona_design.md` | Fig 7 | LLM1 自动生成三种 persona system prompt 及注入机制 | Method · Persona Conditions |
| `fig8_llm2_dialogue_generation.md` | Fig 8 | LLM2 两步生成对话语料（plan → chunk）及 frozen corpus 设计理由 | Method · Stimulus Materials |

## 使用方法

1. 打开 `prompts/<figN>.md`
2. 复制 `## ChatGPT Prompt` 下面的全部内容
3. 粘贴给 ChatGPT（GPT-4o 推荐），要求生成 Python 代码
4. 运行代码，输出存入 `output/`

## 输出命名规范

```
output/
  fig1_overall_framework.png
  fig1_overall_framework.pdf
  fig2_pipeline.png
  ...
```
