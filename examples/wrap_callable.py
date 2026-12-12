from hallucination_cure import Cure, JsonFactSource


def my_llm(prompt):
    return "불은 뜨겁다. 오늘 날씨가 좋다."


cure = Cure([JsonFactSource("knowledge/base")])
safe_llm = cure.wrap(my_llm)
report = safe_llm("예시 응답을 줘")
print(report.render(mode="strict"))
