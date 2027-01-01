"""照谱唱：SoulX-Singer、HubertFA 等，流程在 direct.py。"""
from .. import direct, resing


class SoulX:
    name = "soulx"

    def missing(self):
        try:
            resing.ready()
        except ValueError as exc:
            return [str(exc)]
        return []

    def usable(self, lyrics):
        return direct.usable(lyrics)

    def sing(self, make, lyrics, key, sample, middle, gpu, takes, cleaned, tell):
        return direct.sing(make, lyrics, key, sample, middle, gpu, takes, cleaned, tell)
