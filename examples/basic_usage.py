from hallucination_cure import Cure, JsonFactSource

cure = Cure(sources=[JsonFactSource("knowledge/base")])
report = cure.check("불은 차갑다. 오늘 날씨가 좋다.")
print(report.render(mode="strict"))
print(report.counts)
