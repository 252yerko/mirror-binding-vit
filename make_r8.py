"""
make_r8.py — опыт R (условие 8): собирает e_train_kaggle_r8.py из зарегистрированного e_train_kaggle.py (osf.io/ducms,
md5 9b57fab669f92c845b1b51f09e3197d4) точными заменами. Каждая замена должна найтись ровно один раз, иначе остановка.
Сам e_train_kaggle.py не меняется. Отличия r8 от него — только эти 6 мест:
  1) строка-описание в начале файла;
  2) класс RotCW (поворот PIL-картинки на 90° по часовой стрелке, точная перестановка пикселей, Image.transpose(ROTATE_270));
  3) transforms(): при cond 8 — RotCW первым шагом и на проверке (до Resize 256 / CenterCrop 224), и на обучении;
  4) cpu_transform(): при cond 8 — RotCW первым шагом, до RandomResizedCrop; отражений нет (как в условии 1);
  5) --cond: допустимо 8;
  6) печать md5: имя файла берётся из __file__.
Всё остальное (сеть, рецепт, GPUAug, сверка, контрольные точки, продолжение, время) — байт в байт как в ducms.
ЗАПУСК: python make_r8.py <путь к e_train_kaggle.py> <куда писать e_train_kaggle_r8.py>
"""
import hashlib
import sys

SRC_MD5 = "9b57fab669f92c845b1b51f09e3197d4"
src_path, dst_path = sys.argv[1], sys.argv[2]
s = open(src_path, encoding="utf-8").read()
assert hashlib.md5(s.encode("utf-8")).hexdigest() == SRC_MD5, "e_train_kaggle.py не тот (md5)"

REPL = [
    ('"""\ne_train_kaggle.py — опыт E, полный:',
     '"""\ne_train_kaggle_r8.py — опыт R (условие 8, отдельная регистрация; ПЛАН_ОПЫТОВ_T_R.md): копия зарегистрированного\n'
     '  e_train_kaggle.py (ducms, md5 9b57fab669f92c845b1b51f09e3197d4), собранная make_r8.py. Единственное отличие по существу:\n'
     '  в условии 8 каждая картинка (обучение и проверка) до всех аугментаций повёрнута на 90° по часовой стрелке (RotCW),\n'
     '  отражений нет. Условия 1–5 работают как в оригинале.\n\n'
     'e_train_kaggle.py — опыт E, полный:'),
    ('\ndef transforms(cond, mean, std, train):\n    import torchvision.transforms as T\n    if not train:\n'
     '        return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])\n'
     '    t = [T.RandomResizedCrop(224, scale=(0.25, 1.0))]\n',
     '\nclass RotCW:\n    """Опыт R: поворот PIL-картинки на 90° по часовой стрелке (верх → право), точная перестановка пикселей."""\n\n'
     '    def __call__(self, img):\n        from PIL import Image\n        return img.transpose(Image.Transpose.ROTATE_270)\n\n'
     '    def __repr__(self):\n        return "RotCW(90° по часовой)"\n\n\n'
     'def transforms(cond, mean, std, train):\n    import torchvision.transforms as T\n    rot = [RotCW()] if cond == 8 else []\n'
     '    if not train:\n'
     '        return T.Compose(rot + [T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])\n'
     '    t = rot + [T.RandomResizedCrop(224, scale=(0.25, 1.0))]\n'),
    ('    import torchvision.transforms as T\n    t = [T.RandomResizedCrop(224, scale=(0.25, 1.0))]\n    if cond == 2:\n'
     '        t.append(T.RandomHorizontalFlip(0.5))\n    if cond == 3:\n        t.append(T.RandomVerticalFlip(0.5))\n'
     '    return T.Compose(t + [T.PILToTensor()])',
     '    import torchvision.transforms as T\n    t = ([RotCW()] if cond == 8 else []) + [T.RandomResizedCrop(224, scale=(0.25, 1.0))]\n'
     '    if cond == 2:\n        t.append(T.RandomHorizontalFlip(0.5))\n    if cond == 3:\n        t.append(T.RandomVerticalFlip(0.5))\n'
     '    return T.Compose(t + [T.PILToTensor()])'),
    ('ap.add_argument("--cond", type=int, choices=(1, 2, 3, 4, 5), required=True)',
     'ap.add_argument("--cond", type=int, choices=(1, 2, 3, 4, 5, 8), required=True)'),
    ('print(f"md5 e_train_kaggle.py {hashlib.md5(open(__file__, \'rb\').read()).hexdigest()}", flush=True)',
     'print(f"md5 {os.path.basename(__file__)} {hashlib.md5(open(__file__, \'rb\').read()).hexdigest()}", flush=True)'),
]
for old, new in REPL:
    n = s.count(old)
    assert n == 1, f"замена найдена {n} раз: {old[:60]!r}"
    s = s.replace(old, new)
open(dst_path, "w", encoding="utf-8").write(s)
print("записан", dst_path, "md5", hashlib.md5(s.encode("utf-8")).hexdigest())
