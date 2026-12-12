from hallucination_cure import Cure, Evidence, IndexedSource, get_source, register_source


@register_source("local-notes")
class NotesSource(IndexedSource):
    name = "local-notes"

    def __init__(self):
        self._initialize([Evidence("note-1", "Fire is hot", self.name, meta={"lang": "en"})])


cure = Cure([get_source("local-notes")()])
print(cure.check("Fire is hot").to_dict())
