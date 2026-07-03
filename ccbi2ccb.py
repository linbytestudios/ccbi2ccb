#!/usr/bin/env python3
"""Decompiler for ccbi v16 (Appsomniacs fork of SpriteBuilderX CCBX format).

Primitives (confirmed against CCBXParser.cpp from newnon/cocos2d-x and
byte-level analysis of the game's files):
  - varint: LEB128 (7-bit groups, high bit = continue)
  - signed varint: zigzag (odd -> -(v+1)/2, even -> v/2)
  - float: type byte 0->0.0 1->1.0 2->-1.0 3->0.5 4->zigzag varint 5->4B LE float
  - string: 2-byte big-endian length + utf8
  - cached string: varint index into string table
"""
import sys, struct, json

class Desync(Exception):
    def __init__(self, pos, msg):
        super().__init__(f"@0x{pos:x}: {msg}")
        self.pos = pos

PROP_TYPES = [
    "Position","Size","Point","PointLock","ScaleLock","Degrees","Integer",
    "Float","FloatVar","Check","SpriteFrame","Texture","Byte","Color3",
    "Color4FVar","Flip","BlendMode","FntFile","Text","FontTTF",
    "IntegerLabeled","Block","Animation","CCBFile","String","BlockControl",
    "FloatScale","FloatXY","Color4","NodeReference","FloatCheck",
    "EffectControl","SoundFile","StringRef33","VarAssignment","Type35",
    "Type36","Type37","StringRef38","StringRef39",
]

EASING = ["Instant","Linear","CubicIn","CubicOut","CubicInOut","ElasticIn",
          "ElasticOut","ElasticInOut","BounceIn","BounceOut","BounceInOut",
          "BackIn","BackOut","BackInOut"]

class R:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def byte(self):
        if self.p >= len(self.d):
            raise Desync(self.p, "EOF")
        v = self.d[self.p]; self.p += 1; return v

    def bool_(self):
        return self.byte() != 0

    def uint(self):
        result = 0; shift = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            if not (b & 0x80): return result
            shift += 7
            if shift > 28: raise Desync(self.p, "varint too long")

    def sint(self):
        v = self.uint()
        return -((v + 1) >> 1) if (v & 1) else (v >> 1)

    def float_(self):
        t = self.byte()
        if t == 0: return 0.0
        if t == 1: return 1.0
        if t == 2: return -1.0
        if t == 3: return 0.5
        if t == 4: return float(self.sint())
        if t == 5:
            f = struct.unpack_from('<f', self.d, self.p)[0]
            self.p += 4
            return round(f, 6)
        raise Desync(self.p - 1, f"bad float type {t}")

    def utf8(self):
        n = (self.byte() << 8) | self.byte()
        s = self.d[self.p:self.p + n].decode('utf-8', 'replace')
        self.p += n
        return s

class Parser:
    def __init__(self, data, debug=False):
        self.r = R(data)
        self.strings = []
        self.debug = debug
        self.trace = []
        self.hasPhysics = False

    def t(self, what):
        self.trace.append((self.r.p, what))

    def cstr(self):
        pos = self.r.p
        i = self.r.uint()
        if i >= len(self.strings):
            raise Desync(pos, f"string index {i} out of range")
        if self.debug:
            print(f"  0x{pos:x} cstr[{i}]={self.strings[i]!r}", file=sys.stderr)
        return self.strings[i]

    def log(self, *a):
        if self.debug:
            print(f"    [0x{self.r.p:x}]", *a, file=sys.stderr)

    def parse(self):
        r = self.r
        doc = {}
        magic = bytes(r.d[:4]); r.p = 4
        if magic not in (b'ibcc', b'ccbi', b'xbcc', b'ccbx'):
            raise Desync(0, f"bad magic {magic!r}")
        doc["version"] = r.uint()
        doc["headerFlag"] = r.byte()          # unknown byte after version
        n = r.uint()
        self.strings = [r.utf8() for _ in range(n)]
        doc["strings"] = self.strings

        # sequences
        seqs = []
        nseq = r.uint()
        doc["hasPhysicsBodies"] = r.bool_()
        doc["hasPhysicsNode"] = r.bool_()
        self.hasPhysics = doc["hasPhysicsBodies"]
        for _ in range(nseq):
            s = {"duration": r.float_(), "name": self.cstr(),
                 "id": r.uint(), "chainedId": r.sint()}
            cb = []
            for _ in range(r.uint()):
                cb.append({"time": r.float_(), "callback": self.cstr(),
                           "type": r.uint()})
            snd = []
            for _ in range(r.uint()):
                snd.append({"time": r.float_(), "file": self.cstr(),
                            "pitch": r.float_(), "pan": r.float_(),
                            "gain": r.float_()})
            if cb: s["callbackKeyframes"] = cb
            if snd: s["soundKeyframes"] = snd
            seqs.append(s)
        doc["sequences"] = seqs
        doc["autoPlaySequenceId"] = r.sint()

        doc["appVersion"] = self.cstr()       # e.g. "9.12.0"
        doc["meta2"] = self.cstr()            # e.g. "160"

        # variants ("states") : list of (name, id)
        variants = []
        for _ in range(r.uint()):
            variants.append({"name": self.cstr(), "id": r.uint()})
        doc["variants"] = variants

        # variant override groups: count x (id, numProps, props...)
        groups = []
        ngroups = r.uint()
        for _ in range(ngroups):
            g = {"id": r.uint()}
            g["props"] = [self.read_prop(nested=True)
                          for _ in range(r.uint())]
            groups.append(g)
        doc["variantOverrides"] = groups
        # default-state entries: (propName, type, targetNode, value, trail)
        defaults = []
        for _ in range(r.uint()):
            pname = self.cstr()
            t = r.uint()
            target = self.cstr()
            self.t(f"default '{target}'.{pname} t={t}")
            d = {"target": target, "prop": pname,
                 "type": PROP_TYPES[t] if t < len(PROP_TYPES) else t,
                 "value": self.read_value(t, nested=True)}
            links = [self.cstr() for _ in range(r.uint())]
            if links:
                d["links"] = links
            defaults.append(d)
        if defaults:
            doc["defaultState"] = defaults

        doc["root"] = self.read_node()
        doc["_trailer"] = list(r.d[r.p:])
        doc["_consumed"] = r.p
        doc["_size"] = len(r.d)
        return doc

    def read_prop(self, nested=False):
        r = self.r
        pos = r.p
        t = r.uint()
        name = self.cstr()
        tname = PROP_TYPES[t] if t < len(PROP_TYPES) else f"type{t}"
        self.t(f"prop t={t}({tname}) '{name}' @0x{pos:x}")
        p = {"name": name, "type": tname}
        p["value"] = self.read_value(t, nested=nested)
        return p

    def read_value(self, t, nested=False):
        r = self.r
        if t == 0:   # Position: x, y, corner, xUnits, yUnits, extra
            return {"x": r.float_(), "y": r.float_(), "corner": r.byte(),
                    "xUnits": r.byte(), "yUnits": r.byte(), "extra": r.byte()}
        if t == 1:   # Size: w, h, wUnits, hUnits, extra
            return {"w": r.float_(), "h": r.float_(), "wUnits": r.byte(),
                    "hUnits": r.byte(), "extra": r.byte()}
        if t in (2, 3, 27):  # Point / PointLock / FloatXY
            return [r.float_(), r.float_()]
        if t == 4:   # ScaleLock: x, y, type byte
            return {"x": r.float_(), "y": r.float_(), "flags": r.byte()}
        if t in (5, 7):      # Degrees / Float
            return r.float_()
        if t in (6, 20, 22): # Integer / IntegerLabeled / Animation
            return r.sint()
        if t == 8:   # FloatVar
            return [r.float_(), r.float_()]
        if t == 9:   # Check
            return r.bool_()
        if t == 10:  # SpriteFrame
            return self.cstr()
        if t == 11:  # Texture
            return self.cstr()
        if t == 12:  # Byte
            return r.byte()
        if t == 13:  # Color3 (4 floats per CCBX)
            return [r.float_() for _ in range(4)]
        if t == 14:  # Color4FVar
            return [r.float_() for _ in range(8)]
        if t == 15:  # Flip
            return [r.bool_(), r.bool_()]
        if t == 16:  # BlendMode
            return {"src": r.uint(), "dst": r.uint()}
        if t in (17, 19, 32):  # FntFile / FontTTF / SoundFile
            return self.cstr()
        if t == 23:  # CCBFile: path (+ params when node property)
            if nested:
                return {"path": self.cstr()}
            v = {"path": self.cstr(), "params": []}
            for _ in range(r.uint()):
                uid = r.uint()
                pt = r.uint()
                pn = self.cstr()
                self.t(f"ccbparam uid={uid} t={pt} '{pn}'")
                v["params"].append(
                    {"uid": uid, "name": pn,
                     "type": PROP_TYPES[pt] if pt < len(PROP_TYPES) else pt,
                     "value": self.read_value(pt, nested=True)})
            return v
        if t in (18, 24):  # Text / String: cstr + localized bool
            return {"text": self.cstr(), "localized": r.bool_()}
        if t == 21:  # Block: name + target
            return {"selector": self.cstr(), "target": r.uint()}
        if t == 25:  # BlockControl
            return {"selector": self.cstr(), "target": r.uint(),
                    "ctrlEvents": r.uint()}
        if t == 26:  # FloatScale
            return {"scale": r.float_(), "type": r.uint()}
        if t == 28:  # Color4
            return [r.float_() for _ in range(4)]
        if t == 29:  # NodeReference
            return r.uint()
        if t == 30:  # FloatCheck (guess)
            return {"value": r.float_(), "enabled": r.bool_()}
        if t == 33:  # string ref (descriptionName / frameDescription / FrameSprite)
            return self.cstr()
        if t in (38, 39):  # string refs (animationFile etc.)
            return self.cstr()
        if t == 34:  # VarAssignment
            tt = r.uint()
            return {"target": tt, "name": self.cstr() if tt else None}
        raise Desync(self.r.p, f"unknown prop type {t}")

    def read_keyframe(self, t):
        r = self.r
        kf = {"time": r.float_()}
        easing = r.uint()
        kf["easing"] = EASING[easing] if easing < len(EASING) else easing
        if 2 <= easing <= 7:
            kf["easingOpt"] = r.float_()
        if t == 9:    kf["value"] = r.bool_()
        elif t in (5, 7):  kf["value"] = r.float_()
        elif t == 12: kf["value"] = r.byte()
        elif t == 13: kf["value"] = [r.float_() for _ in range(4)]
        elif t in (0, 4, 27): kf["value"] = [r.float_(), r.float_()]
        elif t in (10, 33, 38, 39): kf["value"] = self.cstr()
        elif t == 22: kf["value"] = r.sint()
        else: raise Desync(r.p, f"keyframe of unhandled type {t}")
        return kf

    def read_node(self):
        r = self.r
        node = {"class": self.cstr(), "baseClass": self.cstr()}
        self.t(f"node {node['class']}/{node['baseClass']}")
        mv = r.uint()
        if mv != 0:
            node["memberVarType"] = mv
            node["memberVar"] = self.cstr()
        anims = []
        for _ in range(r.uint()):
            seq = {"seqId": r.uint()}
            props = []
            for _ in range(r.uint()):
                name = self.cstr()
                t = r.uint()
                self.t(f"animprop t={t} '{name}'")
                props.append({
                    "name": name,
                    "type": PROP_TYPES[t] if t < len(PROP_TYPES) else t,
                    "keyframes": [self.read_keyframe(t)
                                  for _ in range(r.uint())]})
            seq["props"] = props
            anims.append(seq)
        if anims:
            node["animatedSequences"] = anims
        refs = [r.uint() for _ in range(r.uint())]   # unknown ref list
        if refs:
            node["refs"] = [self.strings[i] if i < len(self.strings) else i
                            for i in refs]
        node["uuid"] = r.uint()
        nreg = r.uint()
        next_ = r.uint()
        self.t(f"node {node['class']}/{node['baseClass']} uuid={node['uuid']} nreg={nreg} next={next_}")
        props = [self.read_prop() for _ in range(nreg + next_)]
        if next_:
            for p in props[nreg:]:
                p["extra"] = True
        node["properties"] = props
        params = []
        for _ in range(r.uint()):                    # prefab param overrides
            uid = r.uint()
            t = r.uint()
            pname = self.cstr()
            self.t(f"param uid={uid} t={t} '{pname}'")
            params.append({"uid": uid, "name": pname,
                           "type": PROP_TYPES[t] if t < len(PROP_TYPES) else t,
                           "value": self.read_value(t)})
        if params:
            node["params"] = params
        if self.hasPhysics and r.bool_():            # physics body
            body = {"shape": r.uint(), "cornerRadius": r.float_()}
            if body["shape"] == 0:
                body["polygons"] = [[(r.float_(), r.float_())
                                     for _ in range(r.uint())]
                                    for _ in range(r.uint())]
            elif body["shape"] == 1:
                body["center"] = [r.float_(), r.float_()]
            body["dynamic"] = r.bool_()
            body["affectedByGravity"] = r.bool_()
            body["allowsRotation"] = r.bool_()
            body["density"] = r.float_()
            body["friction"] = r.float_()
            body["elasticity"] = r.float_()
            if r.bool_(): body["mass"] = r.float_()
            if r.bool_(): body["moment"] = r.float_()
            body["categoryBitmask"] = r.sint()
            body["contactTestBitmask"] = r.sint()
            body["collisionBitmask"] = r.sint()
            body["velocity"] = [r.float_(), r.float_()]
            body["velocityLimit"] = r.float_()
            body["angularVelocity"] = r.float_()
            body["angularVelocityLimit"] = r.float_()
            body["linearDamping"] = r.float_()
            body["angularDamping"] = r.float_()
            node["physicsBody"] = body
        kids = [self.read_node() for _ in range(r.uint())]
        if kids:
            node["children"] = kids
        return node


def main():
    files = [a for a in sys.argv[1:] if not a.startswith('-')]
    debug = '-d' in sys.argv
    ok = fail = 0
    for path in files:
        data = open(path, 'rb').read()
        p = Parser(data, debug)
        try:
            doc = p.parse()
            trailer = doc["_trailer"]
            if any(trailer) or len(trailer) > 8:
                print(f"PARTIAL {path}: consumed 0x{doc['_consumed']:x}/"
                      f"0x{doc['_size']:x} trailer={bytes(trailer)[:24].hex(' ')}")
                fail += 1
            else:
                ok += 1
                if len(files) == 1:
                    print(json.dumps(doc, indent=1))
        except Desync as e:
            fail += 1
            pos = e.pos
            ctx = data[max(0, pos-12):pos+12].hex(' ')
            print(f"FAIL {path}: {e}  ctx[{max(0,pos-12):#x}]: {ctx}")
            if debug:
                for tp, tw in p.trace[-12:]:
                    print(f"   trace @0x{tp:x}: {tw}")
        except Exception as e:
            fail += 1
            print(f"ERROR {path}: {type(e).__name__} {e}")
    if len(files) > 1:
        print(f"\n{ok} ok, {fail} failed of {len(files)}")

if __name__ == "__main__":
    main()
