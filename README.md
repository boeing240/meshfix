# meshfix

Один инструмент, который превращает меш после 3D-скана в пригодный для печати:
чистит мусор, зашивает дыры, сглаживает, упрощает сетку и экспортирует STL.
Нарратив: **отсканировал → починил → напечатал**.

## Установка и запуск

```bash
pip install -e .
meshfix                      # или: python -m meshfix
python -m meshfix model.stl  # открыть файл сразу
```

- Windows: можно перетащить STL/OBJ/PLY прямо на `meshfix.bat`.
- Linux: `./meshfix.sh [файл]`.
- В окне модель также открывается кнопкой «Открыть модель…» или перетаскиванием
  файла в окно.

## Сборка exe (Windows)

Готовый файл — `dist/meshfix.exe`: один файл (~217 МБ), без консольного окна,
со splash-экраном на время распаковки. Пересобрать из корня репозитория:

```powershell
python -m pip install pyinstaller
python -m PyInstaller --noconfirm meshfix.spec
```

- `meshfix.spec` — onefile-сборка: точка входа `packaging/entry.py`, явный список
  37 VTK-модулей (PyVista грузит `vtkmodules` лениво через `importlib`), splash
  `packaging/splash.png`, фильтр `.lib`/тестов pymeshlab, исключён шим `vtk`
  (иначе PyInstaller из `if TYPE_CHECKING: from vtk import *` тащит все 156
  модулей VTK).
- Запуск: `meshfix.exe [модель.stl]` или перетащить STL/OBJ/PLY на exe.
- Замеры на Xeon E5-1650: окно появляется через ~9,5 с (распаковка onefile;
  onedir-вариант стартует за ~3,6 с, но это папка ~730 МБ).

## Как пользоваться

Интерфейс пока на английском.

1. Открыть модель (STL / OBJ / PLY) — сразу видно диагностику: Watertight,
   Shells, Holes, Non-manifold edges, Triangles, Volume, Size.
2. Нажать **REPAIR** — конвейер с рекомендованными настройками: чистка,
   удаление мелких обломков, зашивка дыр (≤200 рёбер), сглаживание Taubin,
   авто-упрощение >300k → 300k. Если крупных оболочек несколько — спросит,
   оставить ли только самую большую. Если остались крупные отверстия (>200 рёбер,
   обычно это отверстия детали) — предложит закрыть их реконструкцией Poisson.
   Пока идёт работа, в панели крутится спиннер и полоса прогресса — окно не
   зависает, камеру можно вращать.
3. При необходимости — выделить область: **Brush** — зажать ЛКМ и вести по модели
   (правая кнопка вращает, не выключая кисть), **Box** — протянуть рамку,
   **Hole** — кликнуть по дыре. Затем применить к выделению:
   Fill Hole, Smooth, Delete, Reconstruct (Poisson). Fill Hole закрывает дыру
   заподлицо с поверхностью, даже если у неё рваные внутренние края и есть
   толщина (заплатка подтягивается к плоскости кромки, а углубление в толще
   зашивается на уровне поверхности). В «Advanced»:
   сглаживание пресетами (Light / Medium / Strong), Simplify to N triangles,
   Reconstruct Surface (Poisson), Place on Bed, Show edges.
4. **Save STL…** — бинарный STL, исходный файл не перезаписывается.
   Если модель не готова к печати (NEEDS ATTENTION) — предупредит.
5. Undo / Redo (до 10 шагов), Reset — к исходной модели.

## Статус

- 2026-12-19 — упаковано в один exe (`dist/meshfix.exe`, PyInstaller 6.22.3, onefile,
  windowed, splash); в exe проверены запуск с STL, REPAIR, Poisson, Simplify.
- 2026-12-19 — проверено на реальном скане (296 741 треуг., 123 дыры): «Починить» + Poisson → watertight, 184 750 треуг., готово к печати. Ядро (`src/meshfix/core.py`, 13 тестов) и UI (`src/meshfix/ui.py`), стек: Python + pymeshlab/pymeshfix/trimesh + PySide6 + VTK/PyVista.

## Документация

- [docs/requirements.md](docs/requirements.md) — функциональные требования и критерии приёмки.
- [docs/state.md](docs/state.md) — текущее состояние работ.
