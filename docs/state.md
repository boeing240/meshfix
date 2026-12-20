# Состояние работ

Обновлено: 2026-12-20.

## Цель

Один простой инструмент для починки мешей после 3D-скана:
загрузил → нажал «Починить» → получил STL.

## Сделано

- Собраны и отревьюены функциональные требования: `docs/requirements.md` (v0.1).
- Создан репозиторий GitHub: `boeing240/meshfix` (приватный, ветка `main`).
- Замерена производительность движка pymeshlab (см. ниже), установлен `pymeshfix`.
- Выбран стек: Python-ядро (`pymeshlab` + `pymeshfix` + `trimesh`), UI нативный:
  PySide6 + VTK/PyVista (pyvistaqt), без веба.
- Ядро `src/meshfix/core.py`: загрузка STL/OBJ/PLY (`load_mesh`), запись STL,
  диагностика (`diagnose`: герметичность, оболочки, дыры, нон-манифолд, объём,
  габариты), конвейер «Починить» (`repair` + `RepairParams`/`RepairReport`),
  `keep_largest_component`, `decimate`, `reconstruct_poisson`, `taubin_smooth`,
  `fill_holes` (своя зашивка: выравнивание контура по плоскости кромки, рваные
  внутренние вершины подтягиваются к ней; углубление в толще зашивается
  заподлицо с поверхностью; ear-clipping с запретом диагоналей, совпадающих
  с существующими рёбрами), `smooth_selected`,
  `delete_faces`, `place_on_bed`.
- Новые операции ядра: `loop_diameter` (эквивалентный диаметр петли по площади
  проекции), порог `RepairParams.max_hole_diameter = 3.0` мм (отверстия больше —
  реальные, не зашиваются; `repair` зашивает своей `fill_holes`, а не pymeshlab
  `close_holes`), `smooth_boundary` (выравнивание рваного края),
  `fill_holes(trim_mm=...)` (срез полосы вокруг дыры перед зашивкой),
  `close_end(length=...)` (вытянуть кромку и закрыть торец),
  `make_wall(thickness, direction=outward|inward|both)` (стенка из выделенных
  граней). `Diagnostics.hole_diameters` — диаметры дыр в мм.
- Зашивка ускорена: `_FillIndex` один раз считает нормали/рёбра/границу на
  проход; `_tunnel_fill` зашивает только петли, затронутые удалённой стенкой
  тоннеля (раньше на меше с несколькими дырами всегда возвращал None).
  На реальном скане 296k: repair ~11 с, закрыто 82 дыры ≤3 мм, осталось 34
  (2 реальных отверстия 54 и 42 мм + 29 дефектов 3–12 мм + 3 мелких).
- Тесты `tests/test_core.py`: 21 тест (порог, smooth_boundary, trim, close_end,
  make_wall outward/inward/both, remove_loose_parts, front_facing, реальный STL),
  все проходят.
- UI `src/meshfix/ui.py` (интерфейс на английском): окно PySide6 +
  `pyvistaqt.QtInteractor`, открытие кнопкой/drag&drop/аргументом командной
  строки, диагностика, конвейер Auto Repair в фоне (вопрос про несколько
  крупных оболочек и про закрытие крупных дыр через Poisson), выделение
  Brush/Box/Hole/Part, действия над выделением и всей моделью, Undo/Redo,
  Reset, сохранение STL с предупреждением о проблемах, плавающий отчёт.
  Актуальная раскладка блоков — в README и в записях ниже.
- UI 2026-12-19: поле **Fill holes up to (mm)** (3.0 по умолчанию, идёт в
  `RepairParams.max_hole_diameter`), в статусе диаметры дыр в мм; в Selection —
  галочка **Smooth edge**, поле **Trim rim (mm)**, строка **End length + Close End**,
  строка **Wall (mm) + Outward/Inward/Both + Make Wall**; нажатые и активные
  кнопки синие (`QPushButton:pressed/:checked` в стиле окна, у REPAIR/Save свои
  :pressed). Проверено UI-сценарием: цвет Brush (25,118,210), pressed (67,132,201),
  repair с порогом 3 мм, trim+smooth+fill → watertight, close_end z=12,
  make_wall → watertight 36 мм³.
- UI 2026-12-19 (переработка инструментов): REPAIR с настройкой «Fill holes up
  to» вынесен в отдельный блок; выделение — в отдельном блоке (Brush / Box /
  Hole, галочка **Front side only**, по умолчанию вкл., Clear/Invert); действия
  разложены по вкладкам (Holes, Wall, Clean, Optimize — позже заменены
  списками Action в блоках Selected faces и Whole model). Ядро:
  `front_facing(mesh, face_mask, eye=..., view_dir=...)`,
  `remove_loose_parts(mesh)` → (mesh, shells, faces). Проверено UI-сценарием:
  Box с Front side only выбирает 10 граней (обращённые к камере), без фильтра
  все 36; Brush не берёт заднюю сторону; Remove Loose Parts убрал 2 оболочки
  (24 треуг.) → 1 оболочка.
- UI 2026-12-19 (мультивыделение и складные блоки): выделение нескольких
  областей — **Ctrl** добавляет область, **Alt** убирает, **Undo Sel**
  откатывает последнее изменение (история до 30 шагов, включает Clear/Invert);
  работает для Brush, Box, Hole. **Box** во время протягивания рисует рамку
  (VTK 2D-актёр в экранных координатах; цвет: оранжевый replace, зелёный add,
  красный subtract). **REPAIR** переименован в **AUTO REPAIR** (блок
  **Auto Repair**); блоки **Auto Repair** и **Model report** сворачиваются
  кликом по заголовку; **Log** по умолчанию свёрнут. Проверено UI-сценарием:
  box replace 455 → Ctrl add 1735 → Alt subtract 1557, undo/clear/invert
  откатываются; рамка видна во время drag и скрывается после release; brush
  13 → Ctrl 26 → Alt 13; hole 62 → Ctrl 124 → undo 62; лог скрыт по умолчанию.
- UI 2026-12-19 (инструмент **Part**): клик по грани выделяет связный гладкий
  кусок до резких рёбер; если рёбер нет и вся оболочка гладкая (регион >90%
  меша), выделяется область с отклонением нормали ≤70° от грани клика (чтобы
  клик по гладкому скану давал локальный кусок, а не весь меш). Работает с
  Ctrl/Alt/Undo Sel, галочкой Front side only и кэшем индекса на меш.
  Ядро: `core.PartIndex(mesh, angle_deg=35, spread_deg=70).region(seed_face)`
  и `core.select_part(mesh, seed_face)`; соседство граней — `_face_adjacency`,
  регионы — `connected_components`; `abs(dot)` терпит несогласованные нормали.
  Проверено: box 2 грани → Ctrl 4 → Alt 2 → undo; cylinder 64 (front 28);
  sphere 422 (front 274); 327k сфера: PartIndex 0.25 с, region 0.04–0.09 с;
  23 теста.
- **Сглаживание 2026-12-19 (сохранение формы и рёбер):** `core.taubin_smooth`
  переписан — котангенсные веса (отрицательные cot прижаты к 0, строки
  нормированы, изолированные/дегенератные вершины не двигаются) и закрепление
  вершин на острых рёбрах (двугранный угол >35°), границе и нон-манифолд-швах
  + кольцо граней вокруг них (`ring=1`). Чтобы шум не считался «острым ребром»,
  кандидат оставляют, только если обе соседние грани локально плоские (медиана
  двугранных углов грани с соседями ≤15°); если фильтр отсёк всё, а кандидаты
  были (грубая CAD-сетка вроде 12-гранного куба) — берутся все кандидаты.
  `repair` больше не вызывает pymeshlab Taubin (шаг «Shape-preserving
  smoothing»), `smooth_selected` тоже закрепляет рёбра/границу. Проверено на
  реальном скане (Бачок, 14 372 треуг., 66 мм): 10 шагов — объём +0,04%
  (было +22,6%), габариты 47,81×35,14×65,75 (было 47,57×35,41×67,21), среднее
  смещение 0,03 мм, max 4,84 мм (было 0,80/13,79), острых рёбер с изменением
  угла >5° — 9 из 3053 (было 2942), средний угол острых рёбер 68,8°→68,7°
  (было 37,9°); рендер до/после одинаковый по форме (раньше старый Taubin
  превращал деталь в «каплю»). Шумная сфера (rms 0,149): 10 шагов → rms 0,078
  (старый Taubin 0,056); шумный бокс 10 мм: размер 10,10 (истина 10,0), объём
  1000,1, отклонение от плоскости −39%, углы куба не сдвинулись; 12-гранный
  куб не изменился вовсе (старый Taubin сжал до 8,35×3,35×3,35); 327k сфера:
  10 шагов 1,0 с. Тесты 28 (добавлены сохранение формы/рёбер, границы,
  выделения, repair).
- **Настройки Auto Repair + UX инструментов (2026-12-19):** в `RepairParams`
  флаги шагов `weld`, `remove_fragments`, `repair_non_manifold`, `fill_holes`,
  `smooth`, `simplify` (все `True` по умолчанию), `RepairReport.skipped` — что
  выключено; `repair()` пропускает выключенные шаги. UI: в блоке Auto Repair
  складной **Settings** с галочкой и параметрами на каждый шаг (fragments
  < 1 %, holes ≤ 3.0 мм, smooth 10 шагов, simplify > 300k → 300k), зависимые
  поля гаснут, строка-сводка под кнопкой, **Reset defaults**, сохранение в
  QSettings (`HKCU\Software\meshfix\meshfix`, ключи `repair/*`); в логе
  `Skipped (off): …`; вопрос про Poisson не задаётся, если зашивка выключена.
  Панель разделена: **Tools** (View/Brush/Box/Hole/Part + динамическая
  подсказка, V/B/R/H/P, Esc → View; позже заменено кнопками-иконками
  Brush/Box/Hole/Part в Selection, без режима View), **Selection** (счётчик,
  Undo Sel / Clear / Invert, Front side only; Undo Sel не меняет модель),
  **Selected faces** (действия над выделением; без выделения группа disabled +
  подсказка), **Whole model** (Poisson, Remove Loose Parts, Smooth Model,
  Simplify, Place on Ground, Show edges), **History** (`Undo: <операция>` /
  `Redo: <операция>` / Reset; стек хранит `(mesh, label)`; Ctrl+Z / Ctrl+Y /
  Ctrl+Shift+Z). Тесты 34 (6 новых на флаги); UI-сценарий проверяет дефолты,
  зависимые поля, QSettings, repair с выключенными шагами и с настройками,
  подписи Undo/Redo, хоткеи, Esc, приглушение Selected faces, изоляцию
  Undo Sel; прежний сценарий выделения (Box/Ctrl/Alt/Undo Sel/рамка/Brush/
  Hole) прошёл; скриншоты проверены.
- **Зашивка неплоских дыр (2026-12-19):** `_fill_loop` при самопересечении
  проекции, которое не лечится сглаживанием контура, теперь переходит на
  3D-триангуляцию минимальной площади (`_min_area_triangulation`, ДП по
  интервалам петли, до 400 вершин, с учётом запрещённых диагоналей) вместо
  отказа. На воздуховоде Kawasaki это закрыло 4 упрямые дыры 12.5/6.3/3.0/1.3 мм
  за 10.6 с: остались только 2 реальных отверстия 54.5 и 41.3 мм, nonman=0,
  объём 1 859 950. Тест `test_fill_holes_nonplanar_loop_uses_3d_triangulation`
  (синтетический веер с перекрученным ободом), тесты 35 OK.
- Операции не блокируют окно: все тяжёлые шаги в QThread, диагностика тоже
  считается в фоне (раньше `diagnose` 0,87 с висел в главном потоке), пока идёт
  работа — спиннер + надпись («Repairing model…», «Analyzing model…») +
  неопределённый QProgressBar; максимум заморозки главного потока на скане
  300k — ~0,3 с (pymeshlab держит GIL рывками).
- Лаунчеры: `meshfix.bat` (Windows, можно перетащить файл), `meshfix.sh` (Linux),
  точка входа `python -m meshfix [файл]`, `pyproject.toml` (`gui-scripts`).
- Прогнан сквозной UI-сценарий на синтетическом дефектном меше: загрузка →
  «Починить» (watertight, 1 оболочка) → выделение рамкой/кистью/кликом по дыре →
  зашивка/сглаживание → undo/redo → «Place on Ground» → скриншоты проверены.
- Проверено на реальном скане (Воздуховод Kawasaki ZX14R gen2, 296 741 треуг.,
  1 оболочка, 123 дыры, объём 1,90 л, 169×350×203 мм): «Починить» за ~8 с
  зашивает 114 дыр (94 + 20 мелких), остаются 2 крупных отверстия (1906 и 600
  рёбер); UI спрашивает и предлагает закрыть их Poisson → watertight, 184 750
  треуг., 2,35 л, 8 с. Итог: watertight, 1 оболочка.
- **UI v2 (2026-12-19):** панель переструктурирована — вместо длинной кучи
  блоков: файл, Auto Repair (+Settings), Model report, **Tool** (выпадающий
  список View/Brush/Box/Hole/Part + подсказка), **Selection**, **Selected
  faces** (блок действий появляется только при наличии выделения: список
  **Action** → параметры только выбранного действия → кнопка запуска; у
  **Smooth Selected** своя сила сглаживания `sel_smooth_combo`), **Whole
  model** (та же схема: список Action → параметры → кнопка), Save STL, Log.
  **Undo/Redo** — стрелки **← / →** в отдельной тёмной панели над 3D-видом,
  отдельно от инструментов: подсказка `Back: <операция> (Ctrl+Z)` / `Forward:
  <операция> (Ctrl+Y)`, рядом подпись текущего состояния (`Original model`
  или последняя операция), там же **Reset** и **Show edges**. Галочки
  чекбоксов: в QSS добавлена белая галка (PNG 14×14 генерируется QPainter в
  `%TEMP%\meshfix_ui\check.png`, `image: url("…")` в `:checked`). Проверено
  UI-сценарием (`meshfix_ui_v2_check.py`): дропдауны и страницы параметров,
  хоткеи, стрелки/подписи истории, Place/Smooth/Simplify/Loose Parts, Make
  Wall/Delete/Smooth Selected, Close End/Fill Hole, Auto Repair; скриншоты
  проверены (прокрутка панели 161 px вместо ~800). Тесты: 34 OK.
- **AI-помощник в приложении (2026-12-19):** `src/meshfix/ai.py` — клиент
  OpenAI-совместимого API на stdlib (`urllib`), без новых зависимостей: `chat`
  (`POST {base}/v1/chat/completions`, Bearer-ключ, модель или первая из
  `/v1/models`), `list_models`, ошибки HTTP/сети → `AIError`,
  `build_state_text`/`build_messages` (системный промпт + факты о модели:
  треугольники, watertight, оболочки, дыры и диаметры, нон-манифолд, объём,
  габариты, настройки Auto Repair, последний отчёт, выделение, хвост лога;
  история 8 сообщений), `split_suggestion` (строка `SUGGEST: auto_repair
  hole_size=15` → кнопка применения). UI: блок **AI Assistant** (развёрнут)
  с галочкой **Use AI assistant** (выключена по умолчанию), заголовок
  `AI Assistant · off/ON`, статус «AI is OFF — nothing leaves this computer» /
  «AI is ON — server: …»; поля **Server** (локальный или облачный
  OpenAI-совместимый адрес), **Model** (пусто = первая у сервера),
  **API key** (опционально, Password), **Test connection** (GET `/models`,
  подставляет модель, пишет «Connected: N model(s)»); быстрые вопросы
  **What's wrong? / What next? / Help**, чат, ввод + Ask, индикатор
  «AI is thinking…»; запросы в фоновом QThread (`_ai_workers`, UI и `_idle`
  не блокируются); ответ с `SUGGEST:` показывает кнопку **Apply: Auto Repair
  (holes ≤ 15 mm)** — ставит лимит дыр и запускает Auto Repair (или poisson /
  smooth / simplify / place / loose_parts); при смене модели подсказка
  скрывается, при открытии файла чат очищается. Настройки в QSettings
  (`ai/enabled`, `ai/url`, `ai/model`, `ai/key` — ключ лежит локально
  в реестре/конфиге). При снятой галочке сеть не используется, тело блока
  скрыто. Тесты: `tests/test_ai.py` 15 (endpoint-ы, локальный HTTP-сервер:
  chat/models/ошибки 401/недоступен/битый JSON, промпт и история, разбор
  SUGGEST); UI-сценарий `meshfix_ai_ui_check.py` (фейковый сервер): off по
  умолчанию и ничего не шлётся, Test connection, сохранение настроек, вопрос
  с контекстом (system содержит модель/диагностику/настройки), Bearer-ключ,
  история, применение подсказки → Auto Repair, ошибка недоступного сервера,
  выключение; скриншоты проверены (`meshfix_ai_ui/ai_on.png`, `ai_off.png`).
  Живая проверка: llama-server b13507 + Qwen3.5-2B-Q4_K_M на RX 570 (Vulkan,
  `-ngl 99 -c 8192 --port 8080`) — `/v1/models` отдаёт `models` (полный путь
  к GGUF), ответ про воздуховод на русском за ~20 с (430 токенов, из них
  ~350 — `reasoning_content`), `SUGGEST: poisson (...)` разобран, неизвестный
  `SUGGEST` (например `load_model`) вырезается из текста ответа. `max_tokens`
  в запросе 1024 (иначе reasoning-модель обрывает ответ). `dist/meshfix.exe`
  пересобран и подменён (22:24). Всего тестов 53 OK.
- **UI v3 (2026-12-19):** отчёт **Model report** вынесен из панели в
  верхний правый угол над 3D-видом (белая карточка в `view_layout`,
  выровнена вправо) и по умолчанию скрыт; открывается/закрывается кнопкой
  **▸ Model report** в правом конце верхней панели. Прогресс обработки
  (`busy_frame`: спиннер + надпись + QProgressBar) перенесён из левой панели
  в полосу внизу под 3D-видом, скрыт в простое. Блок **Tool** и выпадающий
  список удалены; режимы выделения — четыре кнопки-иконки (Brush / Box /
  Hole / Part, иконки рисуются QPainter в `_tool_icon`, 48×48) вверху блока
  **Selection**, под ними подсказка; режима View нет (ни одна кнопка не
  нажата — `tool="orbit"`, ЛКМ вращает; повторный клик по активной кнопке
  или Esc снимает режим; горячие клавиши B/R/H/P, V убрана). **AI Assistant**
  вынесен из прокручиваемой панели в плавающую панель поверх 3D-вида в
  правом нижнем углу (`view_area`: `ai_panel` шириной 380 px,
  `WA_NativeWindow`, позиция — `_position_ai_overlay`), добавлена кнопка **Clear**
  (очищает чат, историю и SUGGEST). Настройки подключения — складной блок
  **Connection settings**: по умолчанию скрыт, если не заполнены (URL равен
  `ai.DEFAULT_URL`, модель и ключ пустые); при заполнении раскрывается сам,
  при очистке сворачивается. Проверено UI-сценарием `meshfix_ui_v3_check.py`:
  иконки/хоткеи/Esc, отчёт скрыт по умолчанию и открывается в правом верхнем
  углу, полоса прогресса внизу вида, AI-панель внизу справа, скрытые пустые
  настройки подключения, Test connection, Clear, SUGGEST → Auto Repair, Make
  Wall + Undo; скриншоты `meshfix_ui_v3/*.png` проверены. Тесты 53 OK.
  `meshfix.exe` пересобран (PyInstaller 6.22.3, 216 765 570 байт), подменён
  в `dist/meshfix.exe` и на рабочем столе; smoke-тест запуска с STL прошёл
  (окно `meshfix — mesh repair`). Старый запущенный exe
  был отложен в `%TEMP%`, чтобы подменить файл без закрытия окна; после
  закрытия старых процессов временная копия удалена. (Финальная сборка с
  AI-агентом — ниже.)
- **AI-агент и классификация отверстий (2026-12-19):** в `core.py` добавлены
  `HoleInfo` (diameter, edges, circularity, planarity, tube, kind, reason),
  `Diagnostics.hole_info` и `classify_holes(vertices, faces, loops=None)`:
  реальное отверстие — diameter ≥ 8 мм, circularity ≥ 0.70, planarity ≤ 0.08
  и tube ≤ 0.6 (среднее |dot(нормаль грани, нормаль петли)| по граням у рёбер
  петли: у конца трубы стенка идёт вдоль отверстия, нормали почти
  перпендикулярны плоскости петли → tube ≈ 0; у сферы/плоской стенки ≈ 1).
  Остальные петли — дефекты (мелкие, рваные, непланарные, отверстие в стенке).
  В `ai.py`: системный промпт объясняет реальные отверстия vs дефекты;
  состояние содержит «Real openings…», «Defect holes…», «Hole features…»;
  `sanitize_action` отклоняет `poisson` при наличии реального отверстия и
  ограничивает `auto_repair.hole_size` до `min(opening) - 0.1`;
  `fill_defects` → `auto_repair` с `hole_size = max(defect)*1.15`, но ниже
  отверстия; `safe_plan` (если модель в первом раунде не предложила действий);
  `parse_actions` разбирает строки `ACTION:`/`SUGGEST:`; `wants_agent` ловит
  «fix/почини/исправь/сделай».
  В UI: быстрая кнопка **Fix it** (вместо Help) включает агентный режим:
  `_ai_start`/`_finish_ai`/`_ai_run_next_action`/`_ai_execute_action`/
  `_ai_action_done`; действия (`auto_repair`, `fill_defects`, `poisson`,
  `smooth`, `simplify`, `place`, `loose_parts`) выполняются в фоне через
  `Worker` (`self._worker`), каждая операция кладётся в Undo, результат
  возвращается ассистенту (до 4 раундов `MAX_AGENT_ROUNDS`); `_ai_busy`
  учитывает и HTTP-воркеры, и активного агента. Проверено UI-сценарием
  `meshfix_ai_agent_check.py` (фейковый сервер): отказ `poisson` и ограничение
  лимита в обычном режиме; агент `fill_defects` на синтетическом патрубке
  (2 отверстия 20 мм + рваный дефект 5.8 мм) зашил дефекты (13 закрыто, 2
  осталось), отверстия 20 мм сохранены; Undo откатывает шаг; `poisson` +
  `auto_repair hole_size=60` в агенте → `poisson` отклонён, лимит 19.9;
  fallback safe_plan; скриншот `meshfix_ai_agent/agent_done.png`. Тесты
  `tests/test_core.py` +4, `tests/test_ai.py` +10; всего 67 OK.
  `meshfix.exe` пересобран (PyInstaller 6.22.3, 216 778 265 байт, 23:09),
  подменён в `dist/meshfix.exe` и на рабочем столе (хэш
  `4A4E48006D017CBBA52FB0AC4AFB04BB5696B063B2318CD7EA16F1A3BB4A249F`);
  smoke-тест запуска с STL прошёл (окно `meshfix — mesh repair`).
- **AI-панель поверх 3D-вида (2026-12-19):** `ai_panel` перенесён из
  `view_layout` в `view_area` как дочерний нативный оверлей (`setParent(view_area)`,
  `WA_NativeWindow`), поэтому раскрытие/сворачивание AI и настроек подключения
  не сжимает `plotter` (проверено: геометрия plotter до и после включения AI и
  раскрытия Connection settings совпадает). Позиция — `_position_ai_overlay`:
  ширина `min(380, max(240, ширина_plotter − 16))`, высота по `sizeHint` /
  `heightForWidth`, правый нижний угол plotter с отступом 8 px, затем
  `raise_()`; вызывается из `_relayout_ai`, `_update_ai_ui` и `eventFilter`
  (Resize/LayoutRequest/Show самой панели, Resize `view_area`, Resize/Move
  `plotter`, MouseButtonPress по plotter → `raise_()`). Z-порядок проверен
  через Win32: среди дочерних HWND `view_area` AI-панель выше `plotter`.
  Проверено UI-сценариями `meshfix_ui_v3_check.py` (ALL UI v3 CHECKS PASSED)
  и `meshfix_overlay_check.py` (размер/позиция панели при 1440×900 и
  1300×820, сворачивание/разворачивание), тесты 67 OK, `meshfix_ai_agent_check.py`
  PASSED. `meshfix.exe` пересобран (PyInstaller 6.22.3, 216 779 082 байт,
  23:21), подменён в `dist/meshfix.exe` и на рабочем столе (хэш
  `1EBEAA475089FE4C9673A4D5BC9435324BB1AA0F814040A436FCF2383B9B208E`);
  smoke-тест запуска с STL прошёл (окно `meshfix — mesh repair`,
  Responding=True).
- **Живая проверка AI (2026-12-19, 23:26):** `D:\llama.cpp\llama-server.exe`
  с `D:\models\assistant\Qwen3.5-2B-Q4_K_M.gguf` запущен на
  `http://127.0.0.1:8080/v1` (`-ngl 99 -c 8192 -t 6 --jinja`, Vulkan RX 570,
  PID 15864); `/v1/models` отдаёт одну модель, `ai.chat` через `src/meshfix/ai.py`
  ответил за ~7 с (~33 tok/s). Логи сервера —
  `%TEMP%\llama_server_qwen.{out,err}.log`.
- **AI и выделение (2026-12-19):** `ai.py` — новые действия
  `fill_hole`, `close_end`, `make_wall`, `smooth_selected`,
  `delete_selected` (`SELECTION_ACTIONS`, только по выделению) и
  `select_defects`, `select_holes`, `select_hole index=N`
  (`SELECT_ACTIONS`, модель сама выделяет дыры); `AISuggestion.params`
  допускает числа и строку `direction`; `_PARAM_RANGES`; в состоянии —
  `selected_holes` и номера дыр `#N` в Hole features; `sanitize_action`
  требует выделение, запрещает `fill_hole` при реальном отверстии в
  выделении, проверяет `select_*`; `safe_plan` при выделении дефектной
  дыры возвращает `fill_hole`; `trim_mm` у ИИ ограничен 1 мм (модель
  путала его с диаметром дыры и портила зашивку). Промпты описывают
  работу с выделением и `select_*`. `ui.py`: `_ai_state` передаёт
  `selected_holes`; `_hole_loops_info` / `_selected_hole_info`;
  `_ai_run_select_action` (маска по петлям, Undo Sel); `_ai_execute_action`
  выполняет select-действия синхронно, а для selection-действий передаёт
  снимок маски и параметры контролов; `_ai_run_action_core` — ветки
  fill_hole / close_end / make_wall / smooth_selected / delete_selected;
  `_apply_ai_suggestion` применяет selection-действия и select_*;
  в агентном режиме `sanitize_action` теперь вызывается по очереди перед
  каждым действием (`_ai_run_next_action`), поэтому работает пара
  `select_defects` → `fill_hole`; кнопка **Fix it** при выделении меняет
  запрос на «Fix the selected faces yourself…». Тесты: 77 OK (+10 в
  `tests/test_ai.py`). UI-сценарий `meshfix_ai_selection_check.py`
  (фейковый сервер): `select_defects` + `fill_hole` (554 грани, 2 дыры,
  отверстия 20 мм целы), ручное выделение + Fix it (зашита только одна
  выбранная дыра), SUGGEST + Apply (`fill_hole trim_mm=0.5`, `smooth_selected
  steps=20`), отказ fill_hole на реальном отверстии (SUGGEST и агент),
  `select_hole index=N` + `fill_hole`, `make_wall thickness=1 direction=outward`
  — PASSED; `meshfix_ai_agent_check.py` и `meshfix_ui_v3_check.py` — PASSED.
  Живая проверка с llama-server + Qwen3.5-2B: модель сама выбрала
  `select_defects` и `fill_hole`, после ограничения trim зашила только
  дефекты (2 отверстия 20 мм сохранены); ручное выделение + «Поправь
  выделенное» → зашита только выбранная дыра. `meshfix.exe` пересобран
  (PyInstaller 6.22.3, 216 788 025 байт, 23:48), подменён в
  `dist/meshfix.exe` и на рабочем столе (хэш
  `3FC87C4A1B217B874A5144258AAAA3E210DD5314ADC52E37E9E097BBC1C14297`);
  smoke-тест с STL прошёл (окно `meshfix — mesh repair`,
  Responding=True).
- **Новые инструменты ремонта и умные выделения (2026-12-19):**
  `core.py` — `self_intersection_mask` (pymeshlab),
  `non_manifold_vertex_mask`/`non_manifold_face_mask`, `boundary_face_mask`,
  `sharp_face_mask`, `planar_face_mask` (связные патчи по нормали + SVD-
  плоскостность), `facing_mask`, `outer_inner_face_masks` (глубина внутри
  выпуклой оболочки; для >6000 вершин оболочка по экстремальным и
  фибоначчи-направлениям + 1500 сэмплов), `rough_face_mask` (медианный
  диэдральный угол > 15°, минус плоские патчи), `spike_vertex_mask` /
  `spike_face_mask` (отклонение от среднего соседей / max(0.6·lmean,
  медиана рёбер) > 1.5), `shell_face_mask`, `grow_face_mask` /
  `shrink_face_mask`; `remove_spikes`, `fix_normals` (pymeshlab reorient +
  orient_outward), `meshfix_repair` (pymeshfix), `cut_plane` (осевая
  плоскость + клиппинг треугольников + крышка через fill_holes),
  `remesh_isotropic`, `fill_holes(fair=True)` (`_fair_patch`: веер
  центроидов + расслабление с фиксированной кромкой). `Diagnostics` +
  `non_manifold_vertices`, `self_intersections`, `spikes`, `rough_faces`.
  `_tunnel_fill` исправлен: если после удаления стенки все оставшиеся
  вершины принадлежат стенке (открытая коробка/срез), тоннель не
  применяется — раньше fill_holes/срез схлопывали коробку в дно.
  `ai.py` — новые `select_boundary/sharp/planar/facing/outer/inner/rough/
  spikes/selfint/nonmanifold/shell`, `grow_selection`, `shrink_selection`,
  `select_clear`, `plane_cut`, `remesh`, `fix_normals`, `meshfix`,
  `remove_spikes`, `fill_hole fair=1`; `_PARAM_RANGES`/`_STRING_PARAMS`;
  состояние с новыми метриками, boundary edges, bbox; промпты; `meshfix`
  запрещён при реальных отверстиях и без топологических проблем,
  `plane_cut` проверяет пересечение bbox; `selection_only` (запрос только
  на выделение — только select-действия и остановка), `infer_region_selects`
  (регион по словам запроса), `fallback_actions` (явные команды: срез,
  ремеш, нормали, шипы, самопересечения, стенка, сглаживание, зашивка),
  `parse_actions` делит цепочки через `then`/`->`/`;`; в UI при явной
  команде `single_round` (не даёт 2B-модели уйти в лишние действия).
  `ui.py` — в Selection: список **Select** (15 умных выделений), **Select**,
  **Grow +**, **Shrink −**; в Fill Hole — **Fair patch**; в Whole model —
  **Cut by Plane + Cap** (ось/координата/keep), **Remesh (isotropic)**
  (target edge), **Fix Normals**, **Fix with MeshFix**, **Remove Spikes**;
  отчёт/статус показывают self-intersections, non-manifold vertices, spikes,
  rough faces; `_smart_select_mask`, `_start_smart_select`; `_ai_execute_action`
  передаёт fair/plane/remesh-параметры; `_ai_run_select_action` покрывает
  все select-действия + grow/shrink/clear; `_ai_run_action_core` — новые
  whole-действия; `_apply_ai_suggestion` — новые ветки и fair. Тесты: 95 OK
  (+18 в test_core/test_ai). UI-сценарий `meshfix_newtools_check.py`
  (фейковый сервер) — PASSED; живой прогон llama-server + Qwen3.5-2B —
  PASSED (выделение кромки/лицевой части/шума/внутренних, стенка на
  наружной поверхности, срез z=0, ремеш, нормали, шипы, самопересечения,
  защита отверстий патрубка). `meshfix.exe` пересобран (PyInstaller,
  216 965 137 байт, 00:27), подменён в `dist/meshfix.exe` и на рабочем столе
  (SHA256 `91A92135A5BB8CB9BBED4EF05D5D15CBF89A234C4BB85730DC9E7D4095CD9D27`);
  smoke-тест с STL прошёл (окно `meshfix - mesh repair`,
  Responding=True).

- **Действия по всей модели без выделения + gpt-oss-20b (2026-12-19):**
  в `ui.py` в **Whole model** добавлены `fill_all` (Fill Holes: Max hole,
  0 = все дыры; Trim rim; Fair patch; Smooth edge), `close_all` (Close Ends:
  End length; Smooth edge) и `wall_all` (Make Wall: Thickness; Direction;
  `do_make_wall_all` не запускается, если `boundary_edges == 0` — для
  замкнутой модели make_wall по всем граням даёт лишь сдвинутую копию);
  подсказка в Selected faces ссылается на Whole model; логи
  `_apply_fill`/`_apply_close_end` стали общими. В `ai.py` новые
  whole-model действия `fill_holes` (max_mm, trim_mm, smooth_edge, fair),
  `close_ends` (length, smooth_edge), `make_wall_all` (thickness, direction),
  алиасы, параметры, подписи; guard'ы: fill_holes при реальных отверстиях
  ограничивает max_mm ниже наименьшего отверстия (как auto_repair) и
  trim ≤ 1 мм, close_ends требует открытую границу, make_wall_all —
  открытую поверхность; fallback на «зашей все дыры», «закрой все торцы»,
  «стенка по всей модели»; в `_ai_run_action_core` и `_apply_ai_suggestion`
  добавлены ветки. В `ai.chat`: для модели с «gpt-oss» в имени —
  temperature 1.0, top_p 1.0, reasoning_effort=low, без enable_thinking;
  DEFAULT_TIMEOUT 360 с, MAX_TOKENS 2048 (для gpt-oss — 1024; при пустом
  ответе из одних размышлений один повтор с подсказкой «Do not overthink»);
  при HTTP 400 опциональные поля убираются по очереди; обычные модели без
  изменений. Тесты: 100 OK;
  `meshfix_wholemodel_check.py` (фейковый сервер) — PASSED; регрессии
  v3/agent/selection/newtools — PASSED; живой прогон с gpt-oss-20b
  (llama-server на 8080, тёплый): обычный вопрос 31 с; «Зашей все дыры на
  модели» — модель сама выбрала `ACTION: fill_holes max_mm=0 trim_mm=0
  smooth_edge=1 fair=0` (20 с); «Сделай стенку по всей модели толщиной
  2 мм» — `ACTION: make_wall_all thickness=2 direction=outward` (18 с);
  «Выдели кромку детали» — `SUGGEST: select_sharp angle=30` (9 с, 12 граней);
  защита отверстий патрубка — модель сказала «самопересечений нет»,
  fallback попробовал meshfix и guard пропустил его (real opening 20 мм,
  16 с). До ретрая один прогон упал на «spent all tokens on internal
  reasoning» — добавлены max_tokens 1024 для gpt-oss и один повтор
  с подсказкой «Do not overthink»; после этого прогон прошёл полностью
  (`GPT-OSS LIVE CHECK DONE`). `meshfix.exe` пересобран (PyInstaller,
  216 972 235 байт, 01:01), подменён в `dist/meshfix.exe` и на рабочем столе
  (SHA256 `126D8D8A3D97C7929743ED9537406AAB30FD8A7DD6D0AFF6300C801C9D9300E3`);
  на рабочем столе в этот момент был запущен старый exe — он перенесён в
  `%TEMP%\meshfix_old_running_20261220.exe` (процесс не убивался), новый
  exe скопирован на его место; smoke-тест нового exe с STL прошёл (окно
  `meshfix - mesh repair`, Responding=True).

- **Нейтральные формулировки + плавающий отчёт (2026-12-20):** из интерфейса,
  AI-промптов и документации убраны упоминания 3D-печати: заголовок окна
  `meshfix — mesh repair`, подзаголовок `Mesh repair`, баннер статуса
  **WATERTIGHT**, предупреждение при сохранении
  «The model has unresolved issues (see Model report). Save anyway?»,
  вопросы AI «What is wrong with this model?» / «What should I do next to fix
  this model?», **Place on Ground** (UI/AI/требования),
  в `ai.py` системный/агентный промпты без печати, строка состояния
  `Valid watertight mesh: yes/no` (ключ `print_ready` и внутренние
  `core.place_on_bed`/`d.print_ready` оставлены для совместимости);
  обновлены README, `docs/requirements.md`, `pyproject.toml`, перегенерирован
  `packaging/splash.png` («Mesh repair»). **Model report** вынесен из
  `view_layout` в плавающий нативный оверлей `view_area` (как AI-панель):
  `_position_report_overlay` ставит карточку в правый верхний угол plotter
  (ширина ≤360, отступ 8 px), пересчитывается при Resize/LayoutRequest/Show
  отчёта, Resize `view_area`/plotter, обновлении статуса и изменении размера
  окна; `raise_()` держит отчёт поверх plotter и AI-панели. Проверено
  UI-сценарием `meshfix_report_overlay_check.py`: заголовок/подзаголовок/баннер
  WATERTIGHT/текст AI без «print», открытие отчёта не меняет геометрию
  plotter (0,42,1040,858) до/после и после resize, отчёт внутри plotter
  в правом верхнем углу, Win32 z-order REPORT выше PLOTTER, модель с дырой —
  NEEDS ATTENTION; регрессии v3/overlay/wholemodel/agent/selection/newtools —
  PASSED; тесты 100 OK. `meshfix.exe` пересобран (PyInstaller 6.22.3,
  216 971 450 байт, 09:05), подменён в `dist/meshfix.exe` и на рабочем столе
  (SHA256
  `342B5974FDC8F8FF8C0CE18EFED0CE9AB4B5C655116ACB113E8F65B8168669B2`);
  smoke-тест с STL прошёл (окно `meshfix - mesh repair`, Responding=True).

- **English README, CI и релизы (2026-12-20):** добавлен `README.en.md`
  (полный английский вариант «Как пользоваться» и сборки, ссылки на русскую
  версию), в `README.md` — ссылка на английский и раздел GitHub Actions;
  актуализировано описание `pyproject.toml` (без 3D-печати, extra `build`:
  `pyinstaller`, `pillow`) и описание репозитория GitHub. Workflows:
  `.github/workflows/ci.yml` (тесты на push в `main` и PR) и
  `.github/workflows/release.yml` (по тегу `v*`: тесты, сборка
  `dist/meshfix.exe` на `windows-latest`, SHA256-файл и GitHub Release с
  вложениями; повторный запуск обновляет вложения). Actions запинены по SHA:
  `actions/checkout@3d3c42e5…` (v7.0.1), `actions/setup-python@6d4fd22b…`
  (v7.1.0). Коммиты `0b811a8` (код) и `1d3f138` (docs/CI) запушены в `main`,
  тег `v0.1.0` → `1d3f138`. GitHub Actions: CI run 50590682672 — success,
  Release run 50590683700 — success; опубликован GitHub Release
  https://github.com/boeing240/meshfix/releases/tag/v0.1.0 с `meshfix.exe`
  (217 845 382 Б, SHA256
  `daf5fa9852232df1749f24dfb4407f2e996b26f31f4759fa2314584a79b852ae`)
  и `meshfix.exe.sha256`. Скачанный из релиза exe проверен: SHA256 совпал,
  smoke-тест с STL прошёл (окно `meshfix - mesh repair`, Responding=True).

- **Качество ИИ-фикса и GLM-4.7-Flash (2026-12-20):**
  - **Структурированные ответы:** `ai.chat_reply` шлёт `response_format:
    json_schema` (`answer` + `actions` с enum допустимых действий;
    `response_schema`), системный промпт дополняется `STRUCTURED_PROMPT`;
    при HTTP 400 (сервер не знает schema) или не-JSON ответе — откат на
    текстовый `ACTION:`/`SUGGEST:`. Неизвестные поля (`chat_template_kwargs`,
    `reasoning_effort`, `response_format`, `min_p`, `repeat_penalty`) снимаются
    по очереди при 400.
  - **Верификатор с откатом:** `ai.verify_action(action, before, after)` →
    `(ok, reason, delta)`; правила по группам (заполнение дыр, Poisson,
    MeshFix, сглаживание + рост `rough_faces`, шипы, ремеш/упрощение,
    нормали, срез, стенка, торцы, выделение). Допуск на рост самопересечений
    и non-manifold привязан к исходному числу (`+20` или `+10%` для зашивки,
    `+3` или `+10%` для meshfix), а не к числу треугольников: раньше
    `1% треугольников` на скане 797k давал допуск 7974 и пропускал
    `fill_hole(fair)` с ростом самопересечений 28→703. В UI (`_ai_action_done`) и в
    `ai_eval` результат сравнивается с состоянием до действия, дельта
    показывается в результате, ухудшившее модель действие не применяется
    (rollback), модель получает причину и дельту. `close_end`/`close_ends`/
    `make_wall`/`make_wall_all`, закрывающие реальные отверстия, тоже
    откатываются, если запрос явно не просит закрыть торцы/сделать стенку/
    Poisson (`ai.allows_closing_openings(question)`; «не закрывая отверстия» —
    запрет); вопрос агента хранится в `agent["question"]`.
  - **Авто-параметры из геометрии:** `remesh target_mm` ← медианное ребро
    (`Diagnostics.median_edge`), `make_wall`/`make_wall_all thickness` ←
    2% габарита (0.5–5 мм), `plane_cut at` ← середина bbox, `trim_mm` дыр
    ограничен `2·median_edge` (0.1–1.0 мм); при выделительном действии без
    выделения сообщение подсказывает `select_hole`/`fill_defects`.
  - **Неоднозначные дыры:** `HoleInfo.ambiguous` — только если все 4 условия
    (d 6–12 мм, круглость 0.55–0.85, неплоскостность 0.04–0.14, `tube`
    0.40–0.85); в состоянии `opening ambiguous` + строка «Ambiguous holes:
    ask the user…». Сначала правило было «≥2 из 4» и ошибочно метило
    обычный дефект 7.85 мм в стенке трубы (`tube=0.97`) — GLM отказывался
    его зашивать; сужено, регрессионный тест.
  - **Eval-стенд:** `python -m meshfix.ai_eval` (модуль `ai_eval.py`,
    `--case`, `--real`, `--json`): 9 синтетических кейсов (труба с дефектом,
    «почини», «что не так», шипы, самопересечения, сглаживание с проверкой
    шероховатости, стенка, срез, ремеш) + реальный скан; пишет ответы,
    действия (вкл. select), пропуски, откаты, дельты; тесты с FakeServer.
    В normal-режиме `suggest:` не считается выполненным действием.
  - **GLM-4.7-Flash:** скачан `D:\models\GLM-4.7-Flash-UD-Q4_K_XL.gguf`
    (17 520 169 312 Б, unsloth), `D:\llama.cpp\start-glm.bat`
    (`-ngl 99 -ncmoe 45 -fa on -ctk q8_0 -ctv q8_0 -c 16384 -np 1 -b 1024
    -ub 256 -t 6 -lm none --jinja -fit off`, sampling 0.7/1.0/0.01/1.0),
    `D:\llama.cpp\README-glm.txt`. Архитектура deepseek2 (MLA+MoE), 47
    блоков, 64 эксперта (4 активных), hidden 2048, vocab 154 880.
    Загрузка с HDD 2:19, VRAM в простое 3.44 ГБ, генерация ~5.2 ток/с,
    prefill ~25 ток/с; с `-np 1` кэш префикса переиспользует 82–96% промпта.
    Старый llama-server с gpt-oss на 8080 остановлен (он держал 3.2 ГБ VRAM).
  - **Клиент:** для GLM `temperature=0.7, top_p=1.0, min_p=0.01,
    repeat_penalty=1.0`, локально `enable_thinking=false`; повтор запроса при
    ответе из одних размышлений — теперь для любой модели.
  - **Промпт и допуски (2026-12-20, по итогам eval):** в системный промпт
    добавлен запрет `close_ends`/`make_wall_all` при реальных отверстиях
    (они закрывают все отверстия; на `pipe_fix` GLM выбрал Close Ends и
    получил откат), правило агента «не используй close_ends/make_wall_all,
    пока есть реальные отверстия» и правило доверять дельте метрик (не
    заявлять «исправлено», если дельта показывает рост). `verify_action`
    для зашивки: допуск самопересечений `+20`, `+10%` от исходных или
    `+0.1%` треугольников (бюджет на сливеры зашивки; было `1%` от
    треугольников — 7974 на скане 797k, пропускал SI 28→703; без
    треугольного бюджета откатывалась зашивка 167 дыр ≤3 мм на скане,
    которая добавляет SI 28→62), non-manifold `+3` или `+10%`.
  - **Зашивка 2026-12-20 (ядро, по итогам eval):**
    `_simple_loops` — петля с повторными вершинами (figure-eight, на
    трубе 224 ребра и 33 дубля проекции) делится на простые петли;
    `_face_exists` — зашивка не создаёт грань, которая уже есть (раньше
    дублировались грани «лоскутных» треугольников → 31 nm-ребро);
    подъём вершин к плоскости петли только для вершин с нормалями «сбоку»
    (на выпуклой стенке не поднимаем); проверка самопересечения 2D-проекции
    безусловная (раньше была под `out.any()`); `_real_loops` — `diagnose`
    и `repair` не считают дырами лоскутные 3-петли (треугольник уже есть)
    и вырожденные петли <3 вершин; `repair`: порядок fill →
    `repair_non_manifold` → fill (pymeshlab vertex split рвал кромку на
    сливеры: труба repair давал SI 85, стало 12, nm 0/0, петель 10→6);
    `decimate` после упрощения делает `repair_non_manifold` (на скане
    decimate давал nm_e 0→16, nm_v 5; с ремонтом nm 0/0, SI 41→28).
    Труба (30 778 треуг., 9 петель): `fill_holes` md=6.7 — было closed 7,
    SI 84, nm_e 31, nm_v 8, rough 150 → стало closed 28, SI 10, nm_e 1,
    nm_v 5, rough 22, петель 7 [64,64,3,3,3,2,2]. Реальный скан (SI 28,
    nm_e 3, nm_v 32, spikes 3, rough 46193, 175 дыр): `fill_holes` ≤3 —
    closed 167, дыр 25, SI 62 (было 99), spikes 9, rough 47127; ≤6 —
    closed 185, дыр 10, SI 160 (было 225), spikes 21 (41); все (62.6) —
    closed 194, дыр 2, SI 253 (343), spikes 27 (73); `repair` ≤3 — closed
    169, дыр 26, SI 31, nm_e 0, nm_v 0, spikes 3, 300k треуг., 64.2 с
    (до фикса decimate было nm_e 16, SI 44); `repair` ≤6.7 — closed 192,
    дыр 7, SI 95, nm_e 0, nm_v 0, spikes 8, 67.3 с; верификатор такую
    зашивку теперь принимает (SI 28→31/95 при бюджете 797).
  - **Проверка:** юнит-тесты 141 OK (`python -m unittest discover -s tests`);
    5 UI-сценариев (agent, selection, wholemodel, newtools, report_overlay)
    PASSED после финальных правок; живой UI-сценарий с GLM (6 сценариев)
    прошёл; eval на GLM (`meshfix.ai_eval`, timeout 600): 9/9 синтетических
    PASS — pipe_defects 222.5 с, pipe_fix 332.3 с (2 раунда: select Hole #3 →
    Fill (fair)), pipe_explain 74.2 с, spikes 167.4 с, selfint 159.5 с,
    smooth_noisy 164.1 с, make_wall 245.8 с, plane_cut 108.2 с, remesh 96.4 с;
    реальный скан Kawasaki — FAIL (631.5 с, 4 раунда): `fill_hole(fair)` и
    `auto_repair(≤5 мм)` откатаны (рост самопересечений и non-manifold),
    `meshfix` откатан (не watertight), `Poisson` принят (дыры 175→0,
    watertight, SI 0, шипы 0, но объём +24.2% — чек объёма ≤10% провален,
    и закрыты реальные отверстия патрубка: классификатор даёт 0 openings,
    175 defects).
  - **exe:** пересобран (PyInstaller, 216 988 268 Б, 15:31), smoke-тест OK,
    копия на рабочем столе (SHA256
    `0830f1ae714be0f57ed23bbab755b1f561386dbf4a6f5bde36892dc334925872`).
  - **Зашивка и decimate (2026-12-20, после GLM-eval):** правки ядра
    (см. выше) + `decimate` делает `repair_non_manifold`; тесты 141 OK,
    5 UI-сценариев PASSED.

## В работе

- Этап зафиксирован 2026-12-20: `llama-server` с GLM-4.7-Flash остановлен
  (порт 8080 свободен), фоновых проверок нет. Изменения ИИ-фикса
  (структурированные ответы, верификатор, авто-параметры, ambiguous,
  eval-стенд, промпт, допуски) и MF-01–MF-12 — в `main`.
  MF-12: `benchmarks/mf12.py`, `artifacts/mf12.json` (и база
  `artifacts/mf12_base.json`), `tests/test_mf12.py` (14 тестов), полный
  набор 254 OK; коммит `e3fd88f` и итоговый коммит с замерами.
  Живой повторный прогон GLM на текущем коде не завершён: сервер не успел
  загрузиться до остановки; прежний полный eval — 9/9 синтетики PASS,
  реальный скан FAIL (см. «Следующий шаг»).
- **CI (2026-12-20):** run 50650203438 на `44987dc` падал только на
  `test_mf09.test_t13_repair_uses_tolerance_and_records_simplify`: Simplify
  откатывался (`self_intersections: 4`), т.к. фильтр pymeshlab
  `compute_selection_by_self_intersections_per_face` на CI-результате decimate
  помечал компланарные несмежные грани как самопересекающиеся (4 грани —
  пары (6,460) и (2398,3428), геометрически не пересекаются; локально decimate
  давал другие суммы вершин и SI 0). В `core.py` добавлено уточнение маски:
  `_refine_self_intersection_mask` (AABB-фильтр + `_tri_tri_intersect`:
  разделяющая плоскость, копланарный случай — `_coplanar_overlap`, общие
  рёбра/вершины не пересечение, дубли граней — да), его используют
  `_measure_self_intersections` и `self_intersection_mask`; регрессионный тест
  `test_self_intersections_ignore_coplanar_neighbours` в `tests/test_core.py`
  (проверяет `_refine_self_intersection_mask` напрямую: сырая маска pymeshlab
  зависит от платформы — локально embree-плагин не грузится и фильтр
  помечает копланарное перекрытие, в CI с embree не помечает). Полный набор
  240 OK (Python 3.14 и 3.12); коммиты `4318184`, `2bfeb6b` в `main`; CI run
  50653364623 на `2bfeb6b` — success (240 тестов, 1 skipped).

## План по ИИ (2026-12-19)

- **Замеры стоимости запроса GLM (2026-12-20, `llama-tokenize` на
  UD-Q4_K_XL):** системный промпт агента (`SYSTEM_PROMPT` + `AGENT_PROMPT` +
  `STRUCTURED_PROMPT`) — 3316 токенов; текст состояния на синтетической трубе
  — 396 токенов (списки в `build_state_text` обрезаны до 8 записей); холодный
  запрос ~3712 токенов prefill при 25 tok/s ≈ 150 с (совпадает с 135 с в
  eval). Сообщения пересобираются каждый раунд (`ui._ai_start` →
  `ai.build_messages`: промпт и состояние в одном system-сообщении), поэтому
  при изменении состояния префикс после него пересчитывается (~400 токенов ≈
  16 с за раунд), остальное — генерация (5.2 tok/s ≈ 0.19 с/токен). Резервы
  эффективности: сократить системный промпт (~3316 → 1500–1800 токенов,
  −60–70 с на первый запрос), слать дельту состояния вместо полного,
  `--slot-save-path` для кэша KV на диске, файл модели на SSD (загрузка
  2:19 → ~30 с), квант UD-Q3_K_XL (13.78 ГБ, −21% байт → ~6.3 tok/s),
  gpt-oss-20b (prefill 144 tok/s) как быстрый режим. MTP-весов в GGUF нет
  (`num_nextn_predict_layers=1` в конфиге, 47 блоков без blk.47) →
  `--spec-type draft-mtp` недоступен; у ik_llama.cpp нет Windows-сборок.

- **Сделано:** геометрическое выделение «Part» (см. выше) — «клик → весь
  гладкий кусок» без нейросети.
- **В плане (следующий ИИ-шаг):** крошечный ONNX-классификатор для Auto Repair
  (`onnxruntime` ~17 МБ, модель <1 МБ, офлайн, CPU): признаки дыры/оболочки
  (диаметр, рваность кромки, глубина, тоннель, кривизна) + решения пользователя
  (зашил / оставил) → подсказка, какие дыры реальные, что считать обломком,
  какой порог Auto Repair выбрать. Начинать, когда накопится история решений;
  инференс локальный, без облака.
- **Ресерч UI-помощника и эмбеддингов (2026-12-19):** помощник = маленькая
  локальная LLM + эмбеддинги + детерминированные правила по состоянию.
  - **Чат:** Qwen3.5-2B Q4_K_M (1.22 ГБ) + mmproj F16 (0.64 ГБ) — Apache 2.0,
    201 язык, 262K контекст, нативное зрение. Замеры на RX 570 (Vulkan): ~31
    tok/s текст, скриншот 1351 токенов ~15 с (22 tok/s генерация); CPU ~20 tok/s.
    0.8B (0.51 + 0.20 ГБ): 38 tok/s GPU / 30 CPU, скриншот ~20 с, но качество
    слабое (MMLU-Pro 29.7 против 55.3 у 2B). 2B с подсунутой справкой/состоянием
    отвечает точно; без контекста путает числа и выдумывает параметры → факты,
    числа и выбор действия считать в Python, LLM только формулирует/объясняет.
    Gemma 4 E2B (2.3B active, 5.1B with embeddings, Q4 2.96 ГБ + mmproj 0.94 ГБ)
    в 4 ГБ VRAM со зрением не влезает; LFM2.5-350M (219 МБ) без русского в списке
    языков; Qwen3.5-4B Q4_K_M (2.74 ГБ, Apache 2.0, 97.5% tool-calling) —
    кандидат в основную для 4 ГБ VRAM, но не разворачивается: 2026-12-20
    пользователь подтвердил, что установленная GLM-4.7-Flash его устраивает.
    GLM-4.7-Flash — рабочая модель проекта.
  - **Эмбеддинги:** EmbeddingGemma 2 (Apache 2.0, текст 270M + vision 170M,
    768d/MRL, 8K контекст, 100+ языков; GGUF Q8 296 МБ / Q4 168 МБ, mmproj Q8
    529 МБ) — RAG по справке/FAQ, intent-роутинг, кэш ответов, поиск по
    скриншотам. USER2-small/base (Apache 2.0, 34M/149M, 384/768d, 8K, MTEB-rus
    58.32/61.12, 131/568 МБ) — если справка только на русском. Qwen3-Embedding-0.6B
    (Q8 610 МБ, 32K, 100+ языков) — альтернатива. USER-bge-m3 (62.80 MTEB-rus) /
    bge-m3 тяжелее; LFM2.5-Embedding-350M (нет русского) и jina-v3 (CC-BY-NC) не
    брать; multilingual-e5-small/base (MIT, 512 токенов) — классика.
  - **Рантайм:** установленный llama.cpp b13507 уже поддерживает qwen35, gemma4,
    gemma-embedding2 и mtmd; llama-server даёт `/v1/chat/completions`,
    `/v1/embeddings` и `/embedding` (мультимодальный). Минимальный набор
    llama-server ~38 МБ. Модели в exe не тащить: скачивать на D: при первом
    включении (~2.2 ГБ) или подхватывать существующие; эмбеддер держать на CPU
    (быстро, не ест VRAM), чат — на GPU.
  - **Сделано (2026-12-19):** блок **AI Assistant** в UI и клиент `ai.py`
    (см. «Сделано»): явная галочка Use AI (по умолчанию off), адрес сервера
    (локальный или облачный, OpenAI-совместимый), модель, API-ключ,
    Test connection, чат с контекстом состояния, кнопка применения SUGGEST.
    Эмбеддинги/RAG пока не внедрялись.
  - **UI:** сделано в блоке AI Assistant (см. «Сделано»); осталось из плана:
    приложить скриншот вида к вопросу (VLM) и RAG по справке на эмбеддингах.
  - **Не делать:** нейрозашивку, gpt-oss-20b как обязательный (слишком большая).
    Облачный сервер допускается по явному адресу и ключу в настройках AI
    Assistant; модели в exe не тащить. Скачанные для замеров файлы лежат
    в `D:\models\assistant` (3.4 ГБ, включая недокачанную Gemma 4 E2B) —
    удалить или оставить по решению пользователя.
- **Позже (обсуждалось):** SAM 2.1 / MobileSAM multi-view для семантических
  частей. Нейросетевую зашивку крупных дыр не делать — риск выдуманной
  геометрии.
- **AI-ремонт, когда алгоритм не справляется (2026-12-19):** нужен не чат, а
  ИИ, помогающий именно починить модель. Реалистичные роли по убыванию пользы:
  1) **классификатор «дефект vs реальное отверстие» + авто-порог** (признаки
  дыры: диаметр, периметр/площадь, рваность кромки, глубина/тоннель, кривизна,
  торец ли это; крошечная модель <1 МБ, numpy/ONNX, мс на CPU; учится на
  решениях пользователя или синтетических дырах) — на скане Kawasaki это зашило
  бы 29 дефектов 3–12 мм, оставив 2 реальных отверстия 54/42 мм;
  2) **ИИ-планировщик ремонта (агент над существующими инструментами):**
  перебор стратегий (порог 3/5/8/12/15 мм, trim/smooth edge, локальный Poisson
  вокруг дыры вместо всей модели, Close End, Make Wall, симметрия) + оценка
  кандидатов (watertight, дыры, самопересечения, объём/габариты, отклонение от
  исходной поверхности, число треугольников); маленькая LLM (Qwen3.5-2B) или
  правила выбирают стратегию и объясняют, пользователь подтверждает;
  3) **умные заплатки крупных дыр:** локальный Poisson-патч, зеркало по
  симметрии, подгонка примитивов (плоскость/цилиндр/конус RANSAC), опционально
  2D depth-inpainting (LaMa ONNX 198 МБ, Apache 2.0, CPU) по рендеру глубины —
  с оценкой кандидатов и подтверждением;
  4) **VLM-инспектор** (Qwen3.5-2B vision): по рендерам говорит, какие
  отверстия реальные (торцы воздуховода), а какие дефекты; не генерирует
  геометрию;
  5) эмбеддинги — только поиск похожих случаев/справки, не ремонт.
  **Не рассчитывать:** нейросетевая 3D-зашивка (Self-Prior GCN 2023,
  DeepJoin/DeepMend 2022, point-cloud completion 2026, 2D diffusion completion
  2025, CAD-реконструкция MiCADangelo 2025) — research, GPU/категорийные
  датасеты, нет готовых маленьких ONNX, риск выдуманной геометрии.
  Первый шаг: прогнать на проблемном скане перебор порогов + локальный Poisson
  с оценкой и посмотреть, что реально зашивается.
- **Прогон на воздуховоде Kawasaki (2026-12-19, файл 797 461 треуг., 1 оболочка,
  объём 1.895 л):** 175 петель, 3 non-manifold ребра, 6 несогласованных.
  - Порог `max_hole_diameter` (smooth=False, simplify=False): 3 → 139 закрыто,
    27 осталось, 1 892 260; 5 → 150/16; 8 → 159/7; 12 → 160/6; 15/20/30 →
    160/6. Четыре дыры (12.5, 6.3, 3.0, 1.3 мм) не зашивались ни при каком
    пороге: их кромка неплоская, 2D-проекция самопересекается (у 12.5 мм — 276
    рёбер, 21 вне плоскости, 286 запрещённых диагоналей; у 6.3 — 75/142; у 3.0
    — 105/136; у 1.3 — 15/22). После 3D-DP fallback в `_fill_loop` все 4
    закрываются (10.6 с), остаются 2 отверстия: 54.5 мм (1082 ребра, круглый
    патрубок) и 41.3 мм (3597 рёбер, вырванный кусок стенки ~98×81 мм,
    неплоскостность 15.8 мм).
  - `trim_mm` 3/8: зашивает 32/9, но рушит геометрию (faces 723k/653k, nonman
    13/2–6, объём 1.716/1.543 л). `close_end` на больших петлях: 0 закрыто.
  - pymeshlab `meshing_close_holes`: 50–500 → дыры остаются (5); 1500 → зашил
    54 мм веером/складками; 5000–50000 → грубая мембрана-веер в обоих больших
    отверстиях, 5 дыр, nonman=0.
  - Глобальный Poisson depth 8: 6.6 с, watertight, 183 504 треуг., 2.353 л
    (+24%), сглаживает деталь.
  - pymeshfix: полный меш 76.4 с → watertight=False (1 дыра 0.2 мм); decimate
    300k + pymeshfix 23.2 с → watertight=True, 364 140 треуг., 2.321 л, но
    заплаты больших отверстий бугристые (рендеры `duct_views4`), остальная
    деталь сохраняется.
  - Вывод для ИИ-помощника: (1) классифицировать петли (дефект vs реальное
    отверстие/вырванный кусок) по признакам (диаметр, число рёбер, площадь,
    неплоскостность, доля рёбер вне плоскости) — тогда Auto Repair закрывает
    все дефекты без ручного порога; (2) для крупных петель — планировщик
    стратегий с оценкой (MeshFix-патч, Poisson, плоский срез + крышка, оставить
    отверстие + Make Wall) и подтверждением пользователя; (3) LLM только
    объясняет выбор, геометрию считает Python. Следующий шаг — `smart_repair`
    (numpy-классификатор петель, обучаемый на решениях пользователя) + UI-кнопка.

## План доработки геометрического ядра

Подробные задачи, зависимости и 19 приёмочных сценариев собраны в [плане ремонта сеток](repair-plan.md). Работа по интерфейсу в этот план не входит.

- [x] **A · P0 · MF-01–05** — зафиксировать исходные метрики, исправить диагностику, защитить функциональные отверстия при автоматической зашивке и выполнении AI-команд.
  - **MF-01 сделано (2026-12-20):** генераторы вынесены в `tests/fixtures.py`
    (`box`, `overlapping_boxes`, `open_tube`, `pipe_wall_defect`,
    `noisy_sphere`, плюс `defective_sphere`, `plate_with_ragged_hole`…);
    `tests/test_repair_plan.py` — B1–B4 как `expectedFailure` (падают до
    MF-02–MF-05) + тесты фикстур и повторяемости; `benchmarks/repair.py`
    (`--suite synthetic --seed 42 --output artifacts/repair.json`) с
    метаданными (commit, dirty, python, platform, версии пакетов), метриками
    до/после, временем и пиковой памятью; базовый отчёт —
    `artifacts/repair.json`. Тесты 149 OK (expected failures=4).
  - **MF-02 сделано (2026-12-20):** `_pymeshlab_health` возвращает
    `HealthResult` (числа + `status` ok/failed/unavailable + `errors`), проверки
    вершин и пересечений в отдельных try/except (`_measure_non_manifold_vertices`,
    `_measure_self_intersections`); маски `self_intersection_mask` /
    `non_manifold_vertex_mask` бросают `HealthCheckError` вместо нулей (в UI
    ловится в `apply_select_action`). `Diagnostics` получил `check_status`,
    `check_errors`, `volume_reliable`, `print_ready_reasons` (поля с умолчаниями,
    порядок прежних полей сохранён); `print_ready` = watertight + volume>0 +
    пустой список причин (непустая конечная сетка, без вырожденных/дублированных
    граней, замкнутость, обход, nm-вершины, самопересечения, ориентация оболочек,
    вложенность, положительный объём материала). Вложенность оболочек — через
    point-in-shell (trimesh): внешние наружу, полости внутрь, `orient_outward`
    больше не разворачивает полости по знаку суммы. Для открытых поверхностей
    `volume_reliable=False`, в `verify_action` объёмные критерии отката при этом
    не применяются (state_summary: `volume_reliable`). UI-отчёт показывает
    причины и «Volume (approx)». Тесты: B3/B4 сняты с expectedFailure,
    T01–T03 + тест масок добавлены, 153 теста OK (expected failures=2 — B1/B2,
    это MF-03/04). Бенчмарк: b3_overlap `print_ready` теперь False.
    Живой eval на реальном скане (воздуховод, 797k граней) — FAIL: AI дважды
    запустил Fill Holes (whole model) ≤3 мм, дефекты 175→2, но SI 28→358 и
    шипов 3→51; MeshFix откатился. Это задача MF-03–MF-05 (классификация и
    защита контуров).
  - **MF-03 сделано (2026-12-20):** `boundary_loops` больше не возвращает
    незамкнутые цепочки (обход разветвлённой границы без возврата к старту
    отбрасывается); на графе из 3 граней вокруг ребра остаётся один замкнутый
    цикл. `classify_holes(vertices, faces, loops=None, max_diameter=None,
    protected=None)` считает признаки: диаметр, планарность, округлость,
    выпуклость (ConvexHull), отклонение от эллипса (PCA-нормировка осей),
    `tube` (нормали граней у кромки), продолжение стенки на кольцах 1–2
    (отклонение в плоскости кромки и вдоль оси в долях медианного ребра),
    `edge_ratio`. Намеренное отверстие — гладкая планарная петля (круг или
    эллипс), стенка продолжается вдоль оси (`wall_continuation ≥ 0.5`,
    `tube ≤ 0.35`), размер не важен (Ø2–20 мм, 32/64 сегмента, поворот —
    все `opening`). Уверенный дефект — `tube ≥ 0.6` (дырка в стенке, рваный
    обод). Иначе `ambiguous`. Невалидные контуры (повтор/общие вершины,
    самопересекающаяся проекция, нулевая площадь) — `valid=False`,
    `measured=False`, `review/invalid_boundary`; нулевой диаметр не считается
    измерением. `HoleInfo` получил поля с умолчаниями: `decision`
    (fill/preserve/review), `decision_reason`, `valid`, `measured`,
    `convexity`, `ellipse`, `wall_continuation`, `edge_ratio`, `loop`,
    `center`, `axis`; `kind`/`ambiguous` сохранены. Порядок решения:
    защита → неоднозначность/невалидность → отверстие → лимит размера →
    дефект. Потребители (`actions.select_mask`, `ai.state_summary`/промпт/
    `safe_plan`, `ai_eval`, `ui._selected_hole_info`) проверяют `ambiguous`
    до дефекта; в состоянии AI появилась строка «Uncertain boundaries».
    Порог «<8 мм — дефект» и `ambiguous`-правило «4 признака 6–12 мм» убраны.
    Тесты: T04–T06, порядок решения, сжатая граница, B1 на уровне
    классификации; 159 тестов OK (expected failures=2 — B1/B2 через repair,
    это MF-04). Реальный скан: classify 2.4 с, 175 контуров — fill 125,
    review 50 (invalid_boundary 38, size_limit 7, ambiguous 5), openings 0.
  - **MF-04 сделано (2026-12-20):** `repair` решает по контурам и передаёт
    зашивке явный список `allowed_loops` (решение `fill`); пустой список —
    без обработки; ручной `fill_holes` без `allowed_loops` работает как
    раньше (выделение/маска/«все»). Защищённые контуры (`preserve`)
    запоминаются снимком (`_LoopSnapshot`: центр, нормаль, диаметр,
    периметр, допуск 3 %) до первого изменения; после склейки, фрагментов,
    ориентации, ремонта топологии, зашивки, сглаживания и упрощения шаг
    откатывается, если защищённый контур не найден (взаимно однозначное
    сопоставление `_match_loops`), с записью «rolled back» в отчёт.
    `_tunnel_fill` зашивает только если все затрагиваемые контуры входят в
    разрешённые. `holes_closed` — только фактически исчезнувшие целевые
    контуры; `RepairReport.hole_skips` — причины оставшихся границ
    (`size_limit`, `protected_opening`, `ambiguous`, `invalid_boundary`,
    `fill_failed`); строка отчёта «Open boundaries remaining» вместо
    «Large holes remaining»; UI-вопрос про Poisson показывает причины.
    Лимит: 0 в `repair` отключает зашивку (`Skipped (off)`), отрицательные,
    NaN и нечисловые — `ValueError` в `repair` и `fill_holes`. Тесты: B1/B2
    через `repair` и `actions.auto_repair`, T07 (труба с боковым отверстием
    того же диаметра, что торцы: дефект зашит, торцы сохранены; trim и
    второй проход; подмена защищённого контура при том же числе петель →
    откат), T08 (лимит меньше/равен/больше диаметра дефекта, пустая маска,
    выключенный шаг, ручное «все», ноль и плохие значения). 164 теста OK.
    Бенчмарк: b1/b2 2→2, pipe_wall_defect 3→2, defective_sphere 1→0.
  - **MF-05 сделано (2026-12-20):** `actions.diag_state` добавляет центр
    контура, `core.real_loops` даёт ту же нумерацию, что диагностика
    (`select_mask`, `_selected_holes`). При дефекте не меньше реального
    отверстия `ai.safe_defect_limit`/`sanitize_action`/`safe_plan` выбирают
    по конкретному контуру (решение `fill`), если решения по всем контурам
    известны (`decision` в состоянии); без решений команда пропускается
    («contour choice is unknown»), старый зажим лимита сохраняется для
    мелких дефектов. Выбранная неоднозначная граница (`ambiguous`/`review`)
    не зашивается. `run_action_core` сохраняет 5 элементов кортежа:
    `auto_repair` без изменений возвращает сетку с «(no change)» и
    переиспользует переданную диагностику без полного `diagnose`; ошибки
    `repair`/параметров `fill_holes` — отдельное сообщение «error — …»;
    сводка различает «нет дефектов», «защищённые отверстия» и ошибку.
    `verify_action` отклоняет шаг при неизменной геометрии (`geometry_hash`),
    а также подмену отверстия/дефекта другим контуром при том же количестве
    (`ai.match_holes` по центру и диаметру). В `ai_eval` откат сбрасывает
    выделение, повтор без прогресса останавливает цикл, `_check_openings_kept`
    сравнивает отверстия по геометрии и не считает объём открытой сетки;
    UI-агент тоже останавливает повтор без прогресса и сбрасывает выделение
    при откате. Тесты: `tests/test_mf05.py` (T08 контурный выбор, отказ без
    решений, T15 через `repair`/`actions`/AI с FakeServer, повтор без
    прогресса, откат и очистка маски, подмена отверстия/дефекта,
    переиспользование диагностики, ошибки) — 180 тестов OK.
  - **MF-06 сделано (2026-12-20):** единый исполнитель шагов
    `src/meshfix/steps.py` (`StepExecutor`, `RepairPolicy`,
    `LoopSnapshot`): каждый алгоритм получает копию текущей сетки, кандидат
    проверяется и принимается или откатывается; в памяти только исходник,
    последняя принятая версия и кандидат. Проверки: защищённые контуры,
    потеря и появление границ (новый дефект в новом месте ловится при том же
    общем числе), потеря компонентов, самопересечения изменённых граней со
    всей моделью, отклонение от предыдущего шага и от исходника (при той же
    топологии — максимальное смещение вершин; при перестроении —
    двустороннее расстояние до треугольников, границы и контрольные сечения),
    для локальных шагов — неизменность вне маски и переходной полосы. Откат
    при выходе за допуск, новых дефектах, потере объекта, недоступной
    проверке; итоговая проверка возвращает исходную копию с причиной. Вход
    проверяется до нативного вызова (`validate_mesh`, `validate_mask`,
    `validate_policy` — маска, NaN, допуск). `repair` выполняет все шаги
    через исполнитель, отчёт получил `status`, `goal_met`,
    `remaining_target_defects`, `protected_loops_preserved`,
    `operations` и `reason`; отклонённые шаги не попадают в счётчики и
    `steps`, отменённый итоговой проверкой результат откатывает счётчики.
    Тесты: `tests/test_mf06.py` (T09 две близкие стенки + маска/NaN до
    вызова; T10 ошибка второго шага и два сдвига 0,06 при допуске 0,1;
    T14 повторный запуск на чистой/исправленной модели и все флаги
    выключены; новый дефект при том же числе; измерения отклонений и
    сечений; откат сглаживания по допуску) — 191 тест OK. Бенчмарк без
    изменений: b1/b2 2→2, pipe_wall_defect 3→2, defective_sphere 1→0.
  - **MF-07 сделано (2026-12-20):** единицы сварки зафиксированы замером на
    pymeshlab: `weld_percent` — процент диагонали габарита, 1.0 = 0.01%
    (расстояние = diag × w × 1e-4; на коробке 10 мм w=1 → 0.001732 мм),
    `core.weld_distance` считает это расстояние в мм и проверяется тестом.
    Чистка `clean_duplicates` удаляет точные дубликаты вершин и граней с
    пересчётом индексов, сохраняя порядок вершин/граней (чистая модель
    остаётся побайтно прежней), нулевые грани и несвязанные вершины.
    Близкая сварка `weld_seams` — только через шов: пары разных граничных
    петель, взаимно ближайшие вершины в пределах расстояния, согласованные
    нормали (dot ≥ 0.5), покрытие ≥ 50%, медианный зазор ≤ 0.1 медианного
    ребра; тонкие стенки (замкнутые листы, встречные нормали) и стороны
    узкой щели не свариваются даже при большом `weld_percent`. В
    `remove_fragments` по каждой компоненте считаются площадь, габариты,
    замкнутость, расстояние до основного объекта (до треугольников) и число
    граней; `RepairReport.component_decisions` хранит таблицу решений
    (index, faces, area, bbox, bbox_diagonal, closed, distance, decision,
    reason). Порядок: основная → защищённая (`protected_components`) →
    замкнутая → крупная (грани ≥ max(1, int(крупнейшая×min_component_fraction))
    или площадь ≥ min_component_fraction×площадь основной) → изолированный
    обрывок (открытая, малая, расстояние > её диагонали — удаляется) →
    спорная (открытая малая рядом с телом — сохраняется). Замкнутые мелкие
    детали сохраняются; `large_components` — только main/protected/large.
    `keep_components="all"` (по умолчанию) сохраняет полезные детали,
    `"largest"` — явный шаг «Keep largest component» после удаления мусора
    (суммируется в `removed_components`, `large_components` — наибольшая);
    `keep_largest_component`/`remove_loose_parts` работают как раньше.
    Отрицательные/NaN/нечисловые `weld_percent`, `min_component_fraction`
    (>1) и неизвестный `keep_components` — `ValueError` до диагностики.
    Тесты: `tests/test_mf07.py` (единицы сварки и порог на модели
    известного размера; защита щели 0.2 мм, тонкой стенки и встречных
    листов; контроль индексов при дублях; T11 — корпус, замкнутая деталь,
    россыпь одиночных треугольников и щель 0.2 мм при плотности корпуса ×4:
    удаляется только россыпь, 4 полезных компонента в обоих случаях, щель
    не сварена, решения по компонентам совпадают; закрытая деталь сохранена,
    настоящий мусор удалён; спорный обрывок рядом с телом сохранён;
    защищённая компонента; `keep_components="largest"` совпадает с явной
    командой) — 202 теста OK. Бенчмарк: b1/b2 2→2, pipe_wall_defect 3→2;
    defective_sphere 1→0, components 1→2 (мелкая замкнутая деталь теперь
    сохраняется), removed_components 1→0, print_ready True, объём 4.50.
    `tests/test_core.py::test_repair_makes_printable` обновлён под новую
    семантику (деталь сохранена, основная оболочка после
    `keep_largest_component` — одна замкнутая, объём 3–5).
  - **MF-08 сделано (2026-12-20):** `core.denoise_mesh` (FR-3.7) удаляет
    систематический шум локально: защищает рёбра/границы/швы, плоские
    посадочные грани и вершины вне `allowed_vertex_mask`; шумовые грани
    берутся из `rough_face_mask` и хвоста вариации >2× медианы, растут
    на 1 кольцо по связности без защищённых вершин. Если медиана вариации
    свободных граней >5° и шумных граней ≥5%, шум считается
    распространённым и сглаживаются все свободные грани. Сглаживание —
    группами по 2 итерации `taubin_smooth` без собственного crease-
    фильтра; ошибка — средняя вариация граней области. Для локального шума
    группа принимается при улучшении >5% и очистке шумных граней до ≤75%
    исходного либо при улучшении >25%, для распространённого — при любом
    улучшении >0.1% до лимита; иначе остановка. Чистая сетка без шумных
    граней не меняется, повторный `repair` не дрейфует. В шаге Smooth
    `repair` удаляет шипы `remove_spikes` до и после denoise, сохраняя
    `smooth_iterations` как предел ручных итераций; в отчёт идут
    `Removed spikes` и `Shape-preserving smoothing`. Тесты:
    `tests/test_mf08.py` (7 тестов: шумная сфера RMS, чистая сфера/куб
    без изменений, шип и углы рёбер, выступ рядом с шумом, бугор на сфере,
    T09 две стенки + маска/NaN, остановка без улучшения и лимит итераций) —
    209 тестов OK. Бенчмарк: b1/b2/b3 без изменений; pipe_wall_defect 2038
    граней, 3→2 дыры, объём 8362.76; defective_sphere 4942 грани,
    watertight, 2 компонента, объём 4.501, шипов 0, rough 52, print_ready;
    noisy_sphere объём 33469.1, rough 59, radial_rms 0.0742 (как у старого
    Taubin).
  - **MF-09 сделано (2026-12-20):** `core.decimate` (FR-3.8) вызывает
    `meshing_decimation_quadric_edge_collapse` с защитой границ и топологии
    (`preserveboundary`, `preservetopology`, `autoclean`, `qualitythr=0.1`,
    `optimalplacement=False`), затем чинит нон-манифолд и удаляет
    неиспользуемые вершины. При `tolerance` кандидат проверяется
    двусторонним отклонением до предыдущей/исходной геометрии и сечениями
    политики; при нарушении допуска цель подбирается двоичным поиском между
    целью и исходным числом граней (не более `max_attempts` попыток),
    возвращается наименьший принятый вариант или копия исходного меша;
    более плотный результат не считается ошибкой. В `info` и записи шага
    `Simplify` пишутся запрошенное/фактическое число граней, число попыток,
    причина остановки и максимальное отклонение; `simplify=False` пропускает
    шаг с причиной `disabled`. `point_to_surface` уточняет расстояние
    точным поиском по треугольникам при крупных треугольниках (убрано
    ложное завышение на длинных рёбрах), `section_points` включает
    вершины/рёбра на плоскости сечения, а проверка допуска по сечениям
    сравнивает контуры по отрезкам. Тесты: `tests/test_mf09.py` (9 тестов:
    T13 куб 12288→6144, корпус с каналом Ø2 мм 8064→4032 с watertight,
    выборочным максимумом ≤0.05 мм, диаметром ≤0.1 мм по пяти сечениям и
    осевым просветом; откат к плотной сетке на сфере, лимит попыток, возврат
    исходного, `simplify=False`, открытые границы, сечения на плоскости
    вершин) — 218 тестов OK. Бенчмарк: b1/b2/b3 без изменений;
    pipe_wall_defect 2021 грань, 3→2 дыры, SI 0→0, nm 0→0;
    defective_sphere 4896 граней, 1→0 дыр, SI 6→0, nm 9→0, print_ready
    True; noisy_sphere 5120 граней, radial_rms 0.07424.
  - **MF-10 сделано (2026-12-20):** геометрия заплаток в `core.py`:
    `_fill_loop` строит кандидатов Delaunay и ear-clip через
    `_patch_candidate`, отсеивает их по `_candidate_metrics` (нулевые
    площади, ориентация, `seam_p95`, `dev_p95`, форма), пересечению
    треугольников, пересечению с сетью и толщине (`_patch_intersects_mesh`,
    `_patch_thickness_ok`); `_FillIndex` хранит AABB граней и обновляется
    после зашивки; при отсеве всех кандидатов для гладкого/плоского контура
    зашивка не выполняется, для неоднозначного/рваного остаётся review.
    Локальная плоскость/квадратичная поверхность/две стороны излома
    (`_loop_plane`, `_loop_surface_info`, `_quadric_point`, `_crease_patch`)
    дают гладкие заплатки и сохраняют ребро; разный шаг сетки вдоль шва
    поддержан. Тесты `tests/test_mf10.py` (T16–T17 + существующие углубление
    и толстая стенка) — 9 тестов; полный набор **227 тестов OK**.
    Бенчмарк `benchmarks/mf10.py` (current vs `367fb46`, `artifacts/mf10.json`):
    плоскость/переменный шов — p95/max 0, шов 0° (было 90°);
    сфера — p95 0.0045h / max 0.0064h, шов 0.28° (было p95 0.144h,
    шов 89.7°); цилиндр — p95 0.0062h / max 0.0075h, шов 0.69°
    (было 0.044h, 4.35°); излом 90° — средний угол 90.0°, одна линия
    излома на ребре, отклонение 0° (было 84.6°, 10 рёбер, 44.7°);
    зазор 0.5 мм не соединён, зазор 0.01 мм и плоскость с препятствием
    отклонены без изменения сетки (baseline зашивал); углубление — review
    `invalid_boundary`, толстая стенка — watertight/объём в пределах 2%.
    Ограничения: заплатка стала дороже (сфера 1.4 с против 0.2 с), это
    предмет MF-12; `two_wall_gap_fixture(0.5)` даёт watertight=True при
    2 оболочках — проверять components; живой eval LLM не запускался.
  - **MF-11 сделано (2026-12-20):** пересечения и реконструкция в `core.py`:
    `self_intersection_groups` строит связные кластеры пересекающихся граней
    (грани, расширенная окрестность, компоненты, bbox, центр, диаметр),
    `repair_self_intersections` выбирает локальную правку (удалить грани
    кластера, зашить только новые контуры, проверить SI=0, watertight,
    сохранение компонент и объёма) или `meshfix_repair` как кандидата;
    группа, задевающая ≥2 оболочки, не трогается (`approach="none"`,
    `reason="unresolved_conflict"`, конфликт `separate_bodies`), отклонённые
    кандидаты и причины — в `rejected`. `repair()` выполняет шаг
    «Repair self-intersections» (флаг `RepairParams.repair_intersections=True`),
    `goal_met` требует SI=0, `RepairReport` пишет
    `self_intersections_before/after`, `intersection_approach/resolved/conflicts/rejected`,
    статус `unchanged` и `reason="unresolved_conflict"` при конфликте тел.
    `assess_reconstruction` + `reconstruction_summary` оценивают явную
    реконструкцию Poisson: габариты (допуск 5%), площадь (25%), отклонение
    поверхности p95/max (5% диагонали), каналы по 17 проб на контур
    (блокировка ≥50% проб в пределах 0.1 диаметра). AI: `safe_plan` при SI>0
    без отверстий выбирает `auto_repair` (не meshfix), `sanitize_action` для
    meshfix при SI>0 и shells>1 даёт подсказку «merges intersecting shells»,
    в промпте и примерах «самопересечения» → auto_repair. Тесты
    `tests/test_mf11.py` (10 тестов) + правки `test_mf06`/`test_ai`/
    `test_ai_eval` (кейсы `selfint` и `selfint_conflict`); полный набор
    **239 тестов OK**. Бенчмарк `benchmarks/mf11.py` (current vs `eda6761`,
    `artifacts/mf11.json`): overlapping_boxes — конфликт, 2 оболочки и объём
    16000 сохранены, `goal_met=False`, `unresolved_conflict` (baseline:
    `goal_met=True` без объяснения; meshfix сливает в 1 оболочку, 6666.7);
    folded_box — SI 12→0, `local`, объём 1000, print_ready (baseline обнулял
    SI, удалив вершину складки как шип); hollow_fold — SI 16→0, `local`,
    полость 2 оболочки/7000 сохранена, meshfix-кандидат отклонён
    «components merged or lost (2→1)» (meshfix даёт 1/8000); nested_cubes —
    2/7000 без изменений; folded_fan_open — 3 кандидата отклонены, SI 2
    остаются; open_tube_poisson — оценка: габарит +10%, площадь −21.1%,
    p95 0.06 мм, каналы 0/2, `acceptable=False` (baseline оценки не даёт).
    CI был красным с MF-02: в `pyproject.toml` не было `rtree`, без него
    `shell.contains` и `trimesh.proximity.closest_point` бросали ImportError
    (nesting undetermined, tolerance- и patch-тесты падали); `rtree` добавлен
    в зависимости.
  - **MF-12 сделано (2026-12-20):** производительность и поставка.
    Кэши по версии геометрии (`_mesh_key` — `array_signature` вершин и граней,
    т.е. shape+dtype+CRC32 содержимого; в `core.py` ограниченные кэши
    `_EDGE_CACHE`/`_ADJ_CACHE`/`_NORMAL_CACHE`/`_VFI_CACHE` по 2 записи,
    `_Memo`; `_si_mask` через общий `_measure_ms` (один MeshSet на сетку) и
    `_refine_self_intersection_mask`; удалён медленный numpy-путь SI
    (`_self_intersection_mask_fast`, `_si_pairs`, `_grid_pairs`,
    `_plane_interval`) — он расходился с pymeshlab на пересекающихся кубах;
    `_group_keys` (argsort+cumsum вместо `np.unique`) в `_unique_edges`,
    `_component_closed`, `components`, `diagnose`, `_boundary_directed_edges`,
    `make_wall`; `planar_face_mask` через `eigh`; `spike_vertex_mask` без
    `np.unique`; `_duplicate_face_count` через void-view; локальные кэши
    границ/компонент в `repair()`; `denoise_mesh` — фильтр патчей через
    bincount меток). В `steps.py`: `_INDEX_CACHE`/`_POINTS_CACHE`,
    `_SurfaceIndex` (cKDTree центроидов + радиусы, `r_cut=1.5*median(radii)`),
    `_refine_points` (лимит 2048), `point_to_surface`, `deviation_points`,
    `measure_rebuild_deviation` без `_mesh_arrays`. Сдвиг вершин сбрасывает
    зависимые нормали и пространственный индекс, правка граней — также
    смежность и маски (ключи по содержимому). Обязательные проверки не
    отключались (SI, non-manifold, верификатор шагов, откат).
    Тесты `tests/test_mf12.py` (14: ключи, инвалидация при сдвиге вершин и
    правке граней, ограниченные кэши, стабильность diagnose, warm-cache
    repair). Полный набор **254 теста OK**; CI run 50658426944 на `e3fd88f` —
    success.
    Бенчмарк `benchmarks/mf12.py` (отдельный процесс на размер и режим,
    прогрев + 5 прогонов, медиана/худшее, пик памяти через psapi
    GetProcessMemoryInfo; `--worker --size --modes --runs --seed --timeout
    --output`; сферы-сканы seed 42: 100k — 99 949 граней, 300k — 299 821,
    1M — 999 366; режимы diagnose, repair, repair_simplify, parts).
    `artifacts/mf12.json` (Python 3.14.3, Windows 11 10.0.22631, Xeon
    E5-1650 6 ядер, 32 ГБ; `meta.dirty=true` — на момент замера отличался
    только сам `benchmarks/mf12.py`, `src/` = `e3fd88f`):

    | Размер | diagnose медиана / худшее / пик | repair медиана / худшее / пик | repair_simplify медиана / пик |
    |---|---|---|---|
    | 100k | 1.083 с / 1.087 с / 185 МБ | 9.549 с / 9.878 с / 436 МБ | 9.468 с / 436 МБ |
    | 300k | 3.615 с / 3.630 с / 335 МБ | 29.028 с / 29.157 с / 1087 МБ | 29.025 с / 1088 МБ |
    | 1M | 15.154 с / 15.376 с / 870 МБ | 98.106 с / 98.479 с / 3329 МБ | 125.390 с / 2325 МБ |

    `repair_simplify` на 100k/300k совпадает с `repair`: упрощение в
    `repair()` включается только выше 300k граней; на 1M оно снижает пик
    (3.3→2.3 ГБ), но добавляет ~27 с (`decimate_half` 14.1 с в parts).
    Микрозамеры 1M (холодные, один прогон): diagnose 15.8, SI-маска 10.6,
    non-manifold вершины 1.1, denoise 5.9, remove_spikes 1.1, fill_holes 4.1,
    decimate_half 14.1, point_to_surface 1.4, deviation_points 0.7,
    rough_face_mask 1.2, classify_holes 1.5, planar_face_mask 0.7,
    spike_vertex_mask 0.8; рёбра/петли/компоненты < 0.6 с.
    До/после (`artifacts/mf12_base.json`, `f1c3a34`, 100k): diagnose
    1.709→1.083 с (×1.58), repair 24.347→9.549 с (×2.55), пик 1314→436 МБ
    (×3.0).
    **NFR-4 не выполнен:** ориентир ~30 с repair и ~2 ГБ пика на 1M;
    факт — 98.1 с (×3.3) и 3.33 ГБ (×1.66) на этом же стенде. Причина —
    обязательные повторные проверки SI (`_si_mask` 8 вызовов ≈ 53 с из 106 с
    в профиле) и пик памяти нативных SI/decimate; чтобы уложиться, нужны
    отдельные решения по числу проверок и памяти, а не отключение проверок.
- [x] **B · P1 · MF-06–09** — добавить контроль отклонений и откат, ограничить сварку, удаление фрагментов, сглаживание и упрощение.
- [ ] **C · P2 · MF-10–12** — восстановить форму заплаток, исправлять локальные пересечения, проверить производительность и результат на реальных сканах. MF-10, MF-11 и MF-12 сделаны (замеры в `artifacts/mf12.json`; NFR-4 на 1M не выполнен: 98 с / 3.3 ГБ против 30 с / 2 ГБ); приёмка реальных сканов ещё открыта.

## План доработки UI/UX

[Подробный план интерфейса](ui-ux-plan.md) описывает рабочее окно, управление 3D, поведение команд, состояния ошибок и 18 сценариев приёмки. Проектные решения проверить на прототипе.

- [ ] **Первая поставка · UX-01–03, UX-05–07, UX-09** — прототип, рабочее окно, выбор области, ручные инструменты, сравнение до применения, история и экспорт.
- [ ] **Вторая поставка · UX-04, UX-08** — переход от списка дефектов к модели, защита отверстий и автопочинка с разбором результата.
- [ ] **Третья поставка · UX-10–12** — AI в общем сценарии правки, сечение и отклонения, проверка удобства, доступности и производительности.

## Следующий шаг

- **Текущий этап зафиксирован:** MF-01–MF-12 сделаны и запушены
  (`main`), полный набор тестов 254 OK; сервер GLM
  остановлен, живой повторный прогон на текущем коде не завершён.
  План ремонта (MF-01–MF-12) закрыт, кроме приёмки реальных сканов;
  NFR-4 на 1M не выполнен (98.1 с и 3.33 ГБ против ~30 с и ~2 ГБ, см.
  «Сделано» → MF-12). Дальше — реальные сканы, `smart_repair` и UX-01.
- Реальный скан (воздуховод Kawasaki) в eval: классификатор даёт 0 openings
  (175 defects); после фиксов зашивки `repair` ≤3 мм закрывает 169 дыр
  (175→26), SI 28→31, nm 0/0, 300k треуг. — верификатор принимает;
  остаются 24 дефекта >3 мм (54.4, 41.2, 12.5, 11.9, 6.8…) и вопрос
  реальных отверстий (классификатор). Нужны: признаки крупных реальных
  отверстий в классификаторе (или вопрос пользователю) и `smart_repair`
  для больших дыр; перепроверить живой eval на скане.
- **Модель и качество ИИ (2026-12-20):** рабочая модель — установленная
  GLM-4.7-Flash (пользователя устраивает; Qwen3.5-4B не разворачиваем).
  Изменения ИИ-фикса (структурированные ответы, верификатор, авто-параметры,
  ambiguous, eval-стенд, промпт, допуски) уже в `main` (564aa6a, 82b3634).
  Остаются: `smart_repair` (классификатор петель + выбор стратегии для
  больших отверстий), признаки крупных реальных отверстий/метки пользователя,
  живой повторный eval GLM на текущем коде; MF-10–MF-12 сделаны.
- Для UI/UX начать с UX-01 из [плана интерфейса](ui-ux-plan.md). Сравнить текущие сценарии с прототипом до изменений в ui.py.

- MF-01–MF-09 [плана ремонта сеток](repair-plan.md) сделаны (2026-12-20):
  базовый отчёт `artifacts/repair.json`; достоверная диагностика (статусы
  проверок, причины print_ready, вложенность/ориентация оболочек, объём
  материала, volume_reliable для открытых поверхностей); классификация
  контуров по геометрии кромки и стенки (решение fill/preserve/review,
  невалидные границы не зашиваются); зашивка по явному списку контуров с
  защитой сохранённых границ по геометрии, откатом при потере и причинами
  пропуска в отчёте; согласование `actions`/`ai`/`ai_eval` (выбор по
  контуру, отказ без решений, переиспользование диагностики, различение
  «нет дефектов / защита / ошибка», обнаружение подмены отверстия, остановка
  повтора без прогресса, T15 без AI-сервера); единый исполнитель шагов с
  проверкой отклонений, самопересечений, границ и локальной области,
  откатом и итоговой проверкой (T09, T10, T14); единицы сварки,
  защита шва/щели/тонкой стенки и таблица решений по компонентам с
  сохранением замкнутых деталей (T11); локальное удаление шума и шипов
  с защитой кромок, границ, плоскостей и маски, распространённый шум
  сглаживается по всем свободным граням, повторный `repair` не дрейфует
  (T12); упрощение с допуском с защитой границ/топологии, подбором
  достижимой цели, откатом к лучшему принятому варианту и записью
  запрошенного/фактического числа граней и причины остановки (T13).
  MF-10: геометрия заплаток (локальная поверхность, излом, отсев
  пересечений/толщины, сравнение с `367fb46` в `artifacts/mf10.json`).
  MF-11: локальная правка самопересечений с сохранением оболочек,
  конфликт пересекающихся тел без объединения, оценка явной реконструкции
  Poisson (каналы, габариты, отклонение), сравнение с `eda6761` в
  `artifacts/mf11.json`. MF-12: производительность и поставка (см. выше).

- Реализовать `smart_repair` (классификатор петель + выбор стратегии для
  больших отверстий: MeshFix-патч / Poisson / плоский срез+крышка /
  оставить отверстие + Make Wall).
- Проверить обновлённый `meshfix.exe` на машине без Python; при
  необходимости — иконка exe и подпись. Интерфейс пока на английском.
- Возможные улучшения: ускорить Poisson (depth 7?) и/или авто-упрощение после
  Poisson, качество капсуляции крупных отверстий; VLM-скриншот и RAG по
  справке для ассистента.

## Подводные камни

- **CI / зависимости:** `rtree` — обязательная зависимость ядра
  (`shell.contains` для вложенности оболочек, `trimesh.proximity.closest_point`
  в оценке Poisson и допусках упрощения); без неё `test_repair_plan`,
  `test_mf09`, `test_mf10`, `test_mf11` падают с `ModuleNotFoundError`
  (на windows-latest 3.12 wheel `rtree-1.4.1-py3-none-win_amd64.whl` есть).
- **MF-11 / пересечения:** `meshfix_repair` объединяет пересекающиеся
  оболочки (на `overlapping_boxes` 2→1, объём 16000→6666.7) — в авторежиме
  вместо него `auto_repair`/локальная правка; локальная правка при открытой
  границе отклоняется (рваный край `folded_fan_with_twisted_rim` — все
  кандидаты в `rejected`, SI остаётся 2); в `test_mf06` T14 для проверки
  неизменности граней нужно `RepairParams(repair_intersections=False)`, иначе
  шаг SI меняет сетку; в `ai_eval` кейс `selfint` — складка куба
  (`_folded_box`), а `selfint_conflict` — две оболочки, где верификатор
  откатывает `auto_repair` («no progress: geometry unchanged»);
  `assess_reconstruction` считает `acceptable=False` для Poisson трубы
  из-за габарита +10% (порог 5%) при каналах 0/2.
- **MF-12 / кэши и замеры:** ключ кэша — CRC32 содержимого
  (`array_signature`: shape+dtype+crc32), поэтому любая правка массива
  инвалидирует запись; `_group_keys` возвращает `(uniq, counts, inverse)`
  в порядке сортировки, а не в порядке первого появления, как `np.unique`;
  сырую маску SI pymeshlab всегда уточнять `_refine_self_intersection_mask`
  (см. CI выше); пик памяти в `benchmarks/mf12.py` на Windows брать через
  `ctypes.WinDLL("kernel32")` + `psapi.GetProcessMemoryInfo` с `argtypes`
  (`ctypes.windll` отдавал 0); `parts` чистит кэши перед каждой операцией
  (`_clear_caches`), иначе замеры «тёплые»; в `repair()` упрощение
  включается только при числе граней > 300k, поэтому `repair_simplify` на
  100k/300k равен `repair`; `artifacts/mf12.json` снят с `meta.dirty=true`
  (на момент замера не закоммичен только сам `benchmarks/mf12.py`).
- **MF-10 / заплатки:** `_patch_deviation` в `tests/test_mf10.py` измеряет
  расстояния по индексам новых граней, а не по копии граней; для
  `two_wall_gap_fixture(0.5)` `diagnose` даёт `watertight=True` при двух
  оболочках — проверять `components=2`; `cup_with_ragged_recess` в `repair`
  идёт в `review/invalid_boundary` (сетка не меняется), а прямой `fill_holes`
  без `allowed_loops` использует старый fallback.
- **Действия по всей модели:** `fill_holes` без `max_diameter` зашивает все
  петли, включая реальные отверстия; в UI это ручной выбор пользователя
  (Max hole = All holes), а в AI sanitize ограничивает max_mm ниже
  наименьшего отверстия. `close_end`/`fill_holes` без `face_mask` работают
  по всем петлям. `make_wall(mesh, ones, ...)` на замкнутой модели не
  ошибка, а тихая замена на сдвинутую копию — поэтому UI/AI проверяют
  `boundary_edges > 0`. Открытая коробка (квадратная грань 20 мм) в
  классификаторе считается «реальным отверстием» (circularity 0.785 ≥ 0.70),
  поэтому для тестов fill_holes без отверстий нужна мелкая дыра (< 8 мм).
  Автоматический `repair` с MF-04 зашивает только контуры с решением `fill`
  (`allowed_loops`), а контуры `preserve` (отверстия) защищает снимком
  геометрии и откатывает шаг при их потере; пустой список — без зашивки;
  `max_hole_diameter=0` в `repair` — зашивка выключена, отрицательные и
  нечисловые значения — `ValueError`.
- **gpt-oss-20b:** запускать `start-gpt-oss.bat server` (флаги
  -ngl 99 -ncmoe 22 -fa on -ctk/-ctv q8_0 -c 32768 -t 6 -lm none --jinja
  -fit off --temp 1.0 --top-p 1.0, порт 8080); холодная загрузка с HDD ~2 мин,
  тёплые ответы 12–38 с. Модель — reasoning (harmony): `enable_thinking` не
  использовать, рекомендации OpenAI — temperature 1.0, top_p 1.0;
  `reasoning_effort=low` сокращает размышления. В agent-режиме может
  выдавать `SUGGEST:` вместо `ACTION:` — `parse_actions` принимает оба.
  `ai.chat` шлёт reasoning_effort/temperature/top_p только если в имени
  модели есть «gpt-oss»; при HTTP 400 поля убираются по очереди.
- **`_tunnel_fill` и открытые коробки/срез:** для петли на открытой
  коробке прилегающие боковые грани перпендикулярны плоскости петли, и
  раньше тоннель удалял все стенки, оставляя дно (fill_holes/срез
  схлопывали модель в 4 грани). Теперь после удаления стенки проверяется,
  что оставшиеся вершины не все принадлежат стенке; иначе возвращается
  None и петля зашивается обычной заплаткой.
- **`rough_face_mask`:** нельзя исключать грани на «острых рёбрах» >60° —
  у шумного скана почти все рёбра >60°, и шум пропадал. Исключаются
  плоские патчи (`planar_face_mask`): у куба все грани плоские (rough=0),
  у шумной сферы 1989 rough.
- **`spike_vertex_mask`:** масштаб = max(0.6·средняя длина рёбер вершины,
  глобальная медиана рёбер), порог 1.5. На кубе с вынесенным углом (+40)
  оценка ~1.6; на шумной сфере (σ=1.5, r=20) ловит 76 вершин, чистые — 0.
- **`outer_inner_face_masks`:** глубина = минимум slack по полуплоскостям
  выпуклой оболочки (не максимум!). Для >6000 вершин оболочка строится по
  экстремумам направлений + 1500 сэмплам; на 82k сфере ~2 с (только по
  запросу, не в diagnose).
- **`pymeshfix`:** на копланарно перекрывающихся коробках `repair()`
  возвращает пустой меш (ValueError); `remove_smallest_components=True`
  удаляет меньшую оболочку; MeshFix закрывает все отверстия, включая
  реальные — в AI `meshfix` отклоняется при openings.
- **AI-выбор региона:** запросы только на выделение (`selection_only`)
  фильтруют не-select действия и останавливают агента после раунда;
  явные команды (срез/ремеш/нормали/шипы/самопересечения/стенка) получают
  fallback-действия и `single_round`, чтобы 2B-модель не запускала лишние
  операции. `select_facing` по умолчанию angle=60 (изометрическая камера
  даёт dot≈0.58, при 45° — 0 граней). `parse_actions` делит `then`/`->`.
- **AI-помощник:** `_update_ai_ui` после скрытия/показа `ai_body` вызывает
  `_relayout_ai` (activate layout `ai_content`, `adjustSize`, activate layout
  родителя) — иначе в панели остаётся пустое место от скрытых полей.
  Заголовок `ai_header` перезаписывается в `_update_ai_ui`; обработчик
  `toggled` подключён ПОСЛЕ `_collapsible`, поэтому его текст побеждает.
  Настройки `ai/key` хранятся в QSettings открытым текстом (нужно для
  облачных API) — не логировать ключ. UI-тесты должны удалять QSettings-группу
  `ai` до и после. Строка `SUGGEST:` может прийти в markdown (`**SUGGEST:**`)
  — регулярка допускает `*`, `_`, `` ` `` вокруг. llama-server `/v1/models`
  возвращает `{"models": [{"name": ...}]}` (не только OpenAI-шный `data`);
  Qwen3.5-2B — reasoning-модель: `reasoning_content` отдельно, на ответ
  уходит ~350 токенов размышлений, поэтому `max_tokens` = 1024; имя модели
  у llama-server — полный путь к GGUF, его и надо отправлять в `model`.
- **AI и выделение:** в `_ai_state` `selected_holes` считается по
  пересечению вершин выделенных граней с петлями границы (как в
  `core._selected_loops`); без выделения петли не считаются. В агентном
  режиме нельзя санитизировать весь список заранее: `fill_hole` после
  `select_defects` видел `selected_faces=0` и отбрасывался; теперь
  `sanitize_action` вызывается в `_ai_run_next_action` перед каждым шагом.
  Маленькая Qwen3.5-2B в агентном режиме иногда пишет `SUGGEST:` вместо
  `ACTION:` — `parse_actions` принимает оба, поэтому работает; в
  `AGENT_PROMPT` добавлено «write ACTION: lines, not SUGGEST:». Модель
  также придумывала `fill_hole trim_mm=5.9` (равно диаметру дыры) —
  `trim_mm` режет полосу вокруг кромки и на 5.9 мм съедает геометрию
  (исчезает отверстие/зашивка не находит петлю); `sanitize_action` режет
  `trim_mm` до 1 мм с примечанием. Тесты должны проверять, что отверстия
  патрубка (20 мм) остаются после любых selection-действий.
- **AI-агент (2026-12-19):** `_ai_agent` — словарь `{round, actions, index,
  results}`; `_ai_busy = bool(_ai_workers) or _ai_agent is not None`;
  агентные действия используют `self._worker` (полоса прогресса «AI: …»),
  а не `_ai_workers`; после `set_mesh` из `_ai_action_done` надо вручную
  поставить `self._diag = diag` и `update_status()` (фоновый diagnose потом
  перезапишет тем же). `fill_defects` → `auto_repair` с запасом 15%: без него
  после топологического ремонта петля дефекта подрастает (5.8 → 6.1 мм) и
  не зашивается. `sanitize_action` работает и в обычном режиме (`_finish_ai`
  добавляет «Note: …» к ответу), поэтому `SUGGEST: poisson` на патрубке
  не даёт кнопку Apply. Классификатор: `tube` — среднее |dot(нормаль грани,
  нормаль петли)| по граням, прилегающим к рёбрам петли (граница берётся из
  `_directed_edges`, рёбра с count == 1; поиск граней через
  `np.searchsorted`). У цилиндра (открытые торцы) tube ≈ 0, circularity ≈ 1,
  planarity ≈ 0 → opening; у сферы с отрезанной шапкой (9.7 мм) circularity
  ≈ 0.61, tube ≈ 0.89 → defect; у рваной дыры в стенке circularity ≈ 0.01–0.12,
  tube ≈ 1 → defect. Если у реального патрубка фланец, tube может подрасти —
  порог 0.6; при ложной классификации смотреть `Hole features` в состоянии.
- **UI v3**: AI-панель — отдельный `QFrame` `#aipanel` (ширина 380 px)
  внутри `view_area` поверх `plotter` (`WA_NativeWindow`), не в `view_layout`,
  поэтому `ai_body` не сжимает 3D-вид; позиция считается в
  `_position_ai_overlay` (отступ 8 px от правого нижнего угла `plotter`,
  высота по `sizeHint`/`heightForWidth`), `_relayout_ai` всё ещё нужен для
  пересчёта панели. `ai_conn_toggle` — checkable QPushButton, его
  QSS повторяет `_collapsible` (иначе синий `:checked` из QSS окна).
  `_ai_conn_filled()` считает заполненным URL, отличный от
  `ai.DEFAULT_URL`, либо непустые модель/ключ; `_load_ai_settings` ставит
  `ai_conn_toggle.setChecked(filled)` с `blockSignals`, а
  `_on_ai_settings_edited` синхронизирует checked с filled.
  Кнопки-иконки выделения (`tool_buttons`) — checkable QPushButton без
  QButtonGroup: `_on_tool_btn_clicked` включает режим или сбрасывает в
  `orbit`, `_sync_tool_buttons` синхронизирует checked; без загруженного
  меша они disabled (`_update_buttons`, `idle = has_mesh and _idle`).
  `report_panel` лежит в `view_layout` между topbar и plotter, выровнен
  вправо (`addStretch(1)`), поэтому при открытии сдвигает вид вниз, а не
  перекрывает нативное окно VTK. `busy_frame` — отдельный QFrame внизу
  `view_layout`, после plotter. `_tool_icon` рисует QPixmap 48×48
  (QPainterPath: кисть, пунктирная рамка, кольцо, пазл).
- **Скриншоты оверлея:** `win.grab()` корректно рисует модель и AI-панель
  поверх неё (по нему проверять компоновку); `QScreen.grabWindow(win.winId())`
  (PrintWindow) не захватывает нативный VTK (белый прямоугольник) и может
  показывать дубль нативной панели — это артефакт захвата, а не рендера;
  полный снимок экрана `grabWindow(0)` в отсоединённой сессии чёрный.
  Z-порядок панели над `plotter` проверяется через Win32 `GetWindow`
  (`view_area` — родитель обоих HWND).
- **UI v2**: `QPointF` импортируется из `PySide6.QtCore` (не QtGui).
  Страницы параметров действий — отдельные QWidget, которые прячутся/
  показываются (`setVisible`), а не QStackedWidget (тот резервирует высоту по
  самой высокой странице). Скрытые виджеты не занимают места в layout.
- **Галочки чекбоксов**: Fusion в тёмной теме рисует `:checked` сплошным
  синим без символа; в QSS окна `QCheckBox::indicator:checked` задаёт
  `image: url("...")` с белой галкой (PNG 14×14, рисуется QPainter при
  старте в `%TEMP%\meshfix_ui\check.png`; путь в кавычках на случай пробелов
  в `%TEMP%`). При смене темы/стиля проверить, что галка остаётся видимой.
- **Верхняя панель над 3D-видом** (стрелки истории, Reset, Show edges) —
  отдельный `QFrame` с `objectName="topbar"` и своим QSS; `QFrame {…}` без
  id задел бы QLabel (он тоже QFrame). Undo/Redo больше не в левой панели:
  `_update_buttons` меняет только `toolTip()` стрелок и `history_label`.
- **Selected faces**: `sel_actions_body` скрывается при пустом выделении
  (видна только подсказка), поэтому не надо `setEnabled(False)` на всю
  группу — иначе подсказка тускнеет и блок остаётся громоздким.
- **Зависимости сглаживания**: у Smooth Selected (`sel_smooth_combo`) и
  Smooth Model (`smooth_combo`) отдельные списки силы; не путать при правках.
- `pymeshlab` — колесо cp314 win_amd64 (2025.7.post1), ~57 МБ.
- `pymeshfix` — abi3-колесо (0.18.1), ~1.5 МБ, работает на Python 3.14.
- `trimesh.repair.fill_holes` умеет только «веер» и требует networkx — не использовать
  как основную зашивку.
- STL безразмерный: единицы не определены, размер по умолчанию не меняем.
- **`meshing_close_holes` оставляет выделенными новые грани** (по умолчанию
  `newfaceselected=True`), после чего `meshing_decimation_quadric_edge_collapse`
  молча ничего не делает. Лечится `set_selection_none()` или `newfaceselected=False`.
- При импорте `pymeshlab` часть плагинов не грузится (embree, booleans, 3ds, 3mf, e57) —
  для базового конвейера не критично; 3MF грузить через trimesh/другой путь.
- **`pv.Plotter.clear()` удаляет все источники света** (проверено: 5 → 0), и меш
  рисуется плоским силуэтом. В UI не вызываем `clear()`, а удаляем актёры по имени
  (`remove_actor("mesh")` / `remove_actor("selection")`).
- Выделение граней в pymeshlab задать нельзя (`face_selection_array` read-only) —
  выделение храним как numpy-маску граней и операции над выделением делаем своим
  кодом; выбор по рамке — проекция центров граней в экранные координаты через
  `cam.GetCompositeProjectionTransformMatrix`, кисть — `vtkCellPicker` + cKDTree
  по центрам граней (радиус в мировых единицах из пикселей).
- `QMessageBox.question` модален: в автотестах UI его подменяют, иначе `set_mesh`
  после «Починить» не успевает выполниться до таймера проверки.
- В `main()` подхватывается путь из `sys.argv[1]` (для `meshfix.bat` / `meshfix.sh`).
- Тёмная тема ОС: у `QLabel` со светлым фоном нужно явно задавать тёмный `color`,
  иначе текст белый на белом.
- **`QLabel` с wordWrap и динамическим текстом** (`tool_hint`) не пересчитывает
  высоту в QGroupBox внутри QScrollArea — вторая строка обрезалась; лечится
  `setMinimumHeight(32)` (две строки 11px).
- **QShortcut в PySide6 — из `PySide6.QtGui`** (не QtWidgets); Ctrl+Z/Ctrl+Y
  через `QKeySequence.StandardKey.Undo/Redo`, дополнительно Ctrl+Shift+Z;
  Esc — `QKeySequence(Qt.Key.Key_Escape)`.
- **QSettings** (`QSettings("meshfix", "meshfix")`) пишет в реестр Windows
  `HKCU\Software\meshfix\meshfix` (ключи `repair/*`); при UI-тестах сбрасывать
  `remove("repair")`, чтобы не влиять на следующие запуски.
- **Undo/Redo-стек** хранит `(mesh, label)`; подписи кнопок обновляются в
  `_update_buttons`; все `push_undo("...")` обязаны передавать короткое имя
  операции, иначе кнопка останется «Undo».
- **Selected faces group**: при пустом выделении `sel_actions_group.setEnabled(False)`
  и показывается `sel_actions_hint`; дочерние `setEnabled(idle)` в
  `_update_buttons` не делают их активными, пока родитель disabled.
- **`meshing_close_holes(selfintersection=True)` пропускает часть мелких дыр**
  (на скане — 20 дыр по 3–15 рёбер): их зашивает второй проход с
  `selfintersection=False` и тем же `maxholesize` (крупные >200 рёбер он не трогает).
- Своя зашивка `fill_holes` (ear clipping в лучшей плоскости) на больших непустых
  контурах (1906/600 рёбер) даёт самопересечения и нон-манифолд — для крупных
  отверстий использовать Poisson (кнопка / автовопрос после «Починить»).
  Ear clipping векторизован (1906 рёбер: 55 с → ~3 с), обход рёбер границы
  считается один раз на все дыры (было ~0,27 с на дыру).
- **Дыра с толщиной и рваным краем** (частый случай скана): раньше `fill_holes`
  строил заплатку по best-fit плоскости всего контура, поэтому она уходила
  внутрь «фартуком» от кромки к рваному внутреннему краю (или ставилась на дне
  углубления). Теперь `_fill_loop`: плоскость берётся по нормалям граней,
  прилегающих к контуру (доминирующая поверхность), вершины-выбросы дальше 2%
  диагонали подтягиваются на неё, при самопересечении проекции рваные вершины
  сглаживаются по контуру до простого полигона; `_tunnel_fill`: если контур
  лежит в тоннеле (прилегающие грани перпендикулярны его плоскости), стенки
  тоннеля до выхода на поверхность удаляются, а отверстие зашивается заподлицо.
  Ear clipping запрещает диагонали, уже существующие в меше (иначе неманфолд).
  Проверено синтетикой: толстая стенка (кольцо с рваным сектором) — заплатка
  z=2.88..3.01, watertight; глухое углубление — заплатка z≈4.0, watertight,
  объём = сплошной цилиндр.
- **Порог дыр теперь по диаметру в мм** (`loop_diameter` — эквивалентный диаметр
  по площади проекции петли на её плоскость, не по числу рёбер). Default 3 мм:
  на скане Kawasaki из 123 дыр ≤3 мм оказалось 92 (2 реальных отверстия — 54 и
  42 мм, остальные 29 — 3–12 мм). Если пользователь хочет закрывать больше —
  поднимает поле в UI. Ручной Fill Hole по выделению порог не проверяет.
- **`fill_holes` на 296k**: без оптимизации 44 с (повторные `_boundary_directed_edges`
  и `_edge_faces` на каждую петлю); с `_FillIndex` ~3–4 с на 82 дыры (repair 11 с).
- **`_tunnel_fill` раньше зашивал все петли после удаления стенки** и требовал
  пустой `boundary_loops` — на меше с несколькими дырами всегда возвращал None.
  Теперь зашиваются только петли, содержащие вершины удалённой стенки.
- **`trim_mm`** удаляет грани, у которых любая вершина ближе trim к кромке
  (KD-дерево по вершинам и серединам рёбер петли); на тонкой стенке/у грубой
  сетки полоса может пробить насквозь и создать лишние дыры — это ожидаемо,
  зашиваются все новые петли.
- **`make_wall`**: если все граничные рёбра выделения лежат на границе меша
  (открытый лист/патч) — исходные грани остаются (outward — перевёрнуты,
  inward — как есть), both — две копии ±t/2 без исходных; если патч внутри
  замкнутого меша — outward/inward заменяют грани (выступ/углубление),
  both оставляет меш и добавляет отдельную замкнутую стенку (2 оболочки).
- **Сглаживание**: котангенсные веса с отрицательными cot на неправильных
  треугольниках дают рост вместо сглаживания — clamp cot ≥ 0; нулевые строки
  (изолированные/дегенератные вершины) заменить на identity, иначе вершина
  уезжает в 0. Порог «острых рёбер» 35° на шумном скане ловит шум как рёбра —
  поэтому кандидаты фильтруются по локальной плоскости соседних граней
  (медианный двугранный угол ≤15°), с откатом к сырым кандидатам, если фильтр
  отсёк всё (грубая сетка). `ring=1` вокруг рёбер: на реальном скане закреплено
  53% вершин; без кольца рёбра «плывут» на 1–2 мм. Старый `pymeshlab` Taubin
  не использовать: округляет рёбра, +23% объёма на скане, 12-гранный куб
  сжимает до 8×3×3.
- **Синяя подсветка**: `self.setStyleSheet` в `_build_ui` на MainWindow;
  `:checked` (Brush/Box/Hole) и `:pressed`; у REPAIR/Save собственные :pressed
  в их QSS (иначе widget stylesheet перекрывает).
- Файлы в `Yandex.Disk` — облачные заглушки (атрибут 0x400000): если клиент
  Yandex.Disk не запущен, чтение даёт `OSError 22`; запустить
  `%LOCALAPPDATA%\Programs\Yandex\YandexDisk4\YandexDisk4.exe` и дождаться
  подтягивания файла (атрибут становится 0x20).
- **`core.diagnose` на 300k треуг. занимает ~0,9 с** — вызывать только в фоновом
  потоке (в UI так и сделано: `_start_diagnose` с токеном от устаревших результатов);
  `do_save` берёт кэш `self._diag`.
- **Цепочка операций после диалога** (REPAIR → вопрос про Poisson → Yes):
  проверки должны смотреть только на `self._busy`, а не на `self._idle` (иначе
  идущая в фоне диагностика блокирует запуск Poisson).
- Спиннер в UI — QLabel с кадрами `◐◓◑◒` по QTimer 120 мс + QProgressBar
  `setRange(0, 0)`; окно при этом остаётся отзывчивым (камеру можно вращать).
- **Front side only** — фильтр по нормалям граней относительно камеры
  (`front_facing`), а не по z-буферу/окклюзии: скрытые за передней поверхностью
  грани, чья нормаль смотрит в камеру (дальняя стенка полой детали), могут
  остаться в выделении; для обычных сканов этого достаточно. Для параллельной
  проекции — `view_dir`, для перспективы — `eye`.
- **Рамка Box**: у `vtkRenderer` в VTK 9.7 нет `AddActor2D` — 2D-актёр
  добавляется через `renderer.AddViewProp(actor)`; `vtkPolyDataMapper2D` +
  `vtkCoordinate.SetCoordinateSystemToDisplay()` рисует полилинию в display-
  координатах (`_vtk_pos`: x*dpr, (height-y-1)*dpr), совпадающих с проекцией
  в `_select_rect`. В exe нужные модули (`vtkCommonCore`, `vtkCommonDataModel`,
  `vtkRenderingCore`) уже в `_VTK_MODULES`.
- **Мультивыделение**: режим жеста (`replace` / `add` по Ctrl / `subtract` по
  Alt) фиксируется в `_selection_press`; снимок маски до жеста кладётся в
  историю только если выделение реально изменилось (`_commit_selection_gesture`).
  При `render_mesh` (смена меша/Undo/показ рёбер) история выделения и рамка
  сбрасываются.
- **PartIndex**: рёбра с `count == 1` (граница) и рёбра, где диэдральный угол
  больше 35°, рост останавливают; `count > 2` (нон-манифолд) соединяют грани
  звездой от первой. Fallback по нормали (70°) включается, только если крейсерский
  регион покрывает >90% всего меша (гладкая оболочка без рёбер) — на модели из
  нескольких гладких оболочек клик выделяет всю оболочку-компоненту. Индекс
  кэшируется в UI (`_part_index`) и сбрасывается в `render_mesh`; на 327k гранях
  построение ~0.25 с, повторный клик ~0.04–0.09 с.
- **Чекбоксы в тёмной теме**: Fusion рисовал снятый `QCheckBox` синим квадратом
  (не отличить от включённого); в QSS окна заданы `QCheckBox::indicator`
  (снят — тёмный с рамкой, включён — синий #1976d2).
- **Упаковано в exe:** `dist/meshfix.exe` — PyInstaller 6.22.3, onefile, windowed
  (без консоли), splash `packaging/splash.png`, ~217 МБ, окно через ~9,5 с
  (распаковка onefile). Спека `meshfix.spec`, entry `packaging/entry.py`.
  Проверено в exe: запуск с STL в аргументе, REPAIR (+ диалог оболочек), Poisson,
  Simplify; `pyi_splash.close()` вызывается в `main()` после `window.show()`.
  Тонкости: PyVista грузит `vtkmodules` лениво через importlib — в спеке явный
  список 37 модулей (замерены прогоном полного UI-сценария); шим `vtk` исключён
  (иначе PyInstaller из `if TYPE_CHECKING: from vtk import *` тащит все 156
  модулей VTK); `.lib` и `tests` pymeshlab отфильтрованы. Сравнение: onedir ~730 МБ,
  окно за 3,6 с; onefile ~217 МБ, окно за ~9,5 с (с splash).
- Исправлено выделение мышью: раньше `SelectionStyle` (подкласс
  `vtkInteractorStyleTrackballCamera` с переопределением `OnLeftButtonDown`)
  не срабатывал — VTK 9.7 не вызывает Python-переопределения методов стиля
  (проверено и на голом `vtkRenderWindowInteractor`), поэтому ЛКМ крутила камеру.
  Теперь `MainWindow` ставит `eventFilter` на `plotter` (QOpenGLWidget): при
  активном инструменте перехватывает ЛКМ (press/move/release) до VTK, координаты
  переводятся как в pyvistaqt (`x*dpr`, `(height-y-1)*dpr`), правая кнопка —
  своя орбита (`cam.Azimuth/Elevation`). Проверено реальной мышью: Brush 22 грани,
  Box 252, Hole 46, правая кнопка вращает, выделение сохраняется.
- **GLM-4.7-Flash на RX 570 4 ГБ:** при `-ncmoe 44` Vulkan падает с
  `ErrorOutOfDeviceMemory` уже при загрузке (старый gpt-oss-сервер на 8080
  держал 3.2 ГБ VRAM — убить его перед запуском); `-ncmoe 45` + `-b 1024
  -ub 256` грузится и работает (VRAM 3.44 ГБ, запас ~0.5 ГБ). С `-np 4`
  сервер выбирал слот по LRU и терял кэш префикса — с `-np 1` выбирает по
  LCP similarity и переиспользует 82–96% промпта (первый запрос ~2 мин,
  следующие 35–145 с). Системный промпт ~12.5k символов (~3k токенов) —
  основная часть prefill.
- **ambiguous-эвристика:** правило «≥2 из 4 признаков» метило обычный дефект
  7.85 мм в стенке трубы (`tube=0.97`, круглый, плоский) как неоднозначный,
  и GLM отказывался его зашивать; затем требовались все 4 условия с `tube`
  0.40–0.85. В MF-03 эвристика заменена признаками кромки и продолжения
  стенки (см. MF-03 в плане ремонта).
- **Eval на GLM:** после пропуска `fill_hole` без выделения модель в
  следующем раунде галлюцинировала «дыра уже зашита» — в сообщение пропуска
  добавлена подсказка (`fill_defects` / `select_hole`). `--real` добавляет
  кейс к 9 синтетическим, а не заменяет их.

## Замеры производительности (2026-12-19)

Синтетический скан: икосфера 8-го уровня + шум 0,4 % + вырезанная дыра + оторванный
кубик; 1,26 млн треугольников, 63 МБ бинарного STL. Машина: Xeon E5-1650, 32 ГБ.

| Шаг | Время |
|---|---|
| Загрузка STL (pymeshlab) | 4,8 с |
| Загрузка STL (trimesh, process=False) | 2,5 с |
| merge close vertices | 0,56 с |
| remove duplicate vertices / null faces | 0,15 / 0,02 с |
| remove small components | 1,0 с |
| repair non-manifold edges / vertices | 0,85 / 0,92 с |
| close holes (≤200 рёбер) | 0,99 с |
| Taubin 10 шагов | 2,16 с |
| decimate 1,26M → 300k | ~16 с |
| топологические метрики | 1,2 с |
| Screened Poisson depth 8 | 10,4 с |
| сохранение STL | 0,75 с |

Пик памяти процесса: ~1,4 ГБ (конвейер), ~1,9 ГБ (с Poisson).

## Реальный скан (2026-12-19)

Воздуховод Kawasaki ZX14R gen2, 296 741 треуг., 150 400 вершин, 14,8 МБ STL.

| Шаг | Время |
|---|---|
| Загрузка + сварка | 1,05 с |
| Диагностика (123 дыры, 4343 граничных ребра) | 0,88 с |
| «Починить» (114 дыр закрыто, 2 крупных осталось, Taubin 10) | 6,7–7,9 с |
| Poisson depth 8 (184 750 треуг., watertight) | 7,9 с |
| Сохранение STL | 0,1–0,75 с |
