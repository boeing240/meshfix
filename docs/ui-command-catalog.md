# Каталог команд интерфейса (UX-06)

Формальный каталог: каждая строка раздела 5 [UI/UX-плана](ui-ux-plan.md) сопоставлена с командой нативного окна `src/meshfix/ui.py`. Каталог проверяется вместе с `tests/test_ui_wiring.py`; при изменении команды обновляются оба места.

Общие правила для всех команд:

- **Область** — вкладки инспектора: Select (локальные команды над выделенными гранями) и Model (команды над всей моделью). Отдельного переключателя области нет. Локальный запуск требует выделения: без маски кнопка «<Команда> (selection)» заблокирована и блок Selected faces показывает подсказку; очистка маски блокирует локальный запуск до нового выбора. Раскладка — старая (до Studio 09): топбар внутри области вида, вкладки Repair / Select / Model / History / Log, большая кнопка AUTO REPAIR во вкладке Repair; новые инструменты разложены по этим вкладкам.
- **Предпросмотр** — любая изменяющая команда ставит результат в `doc.preview` (`_apply_result` / `_stage_result`), показывается сравнение Before / After, Apply / Cancel; вторая изменяющая команда при открытом предпросмотре заблокирована.
- **История** — `push_undo(метка)` до расчёта; Apply добавляет шаг истории, Cancel в историю не пишет.
- **Защита** — защищённые контуры (`RepairPolicy.protected_loops`) исключаются из Fill Holes All и блокируют Auto Repair при несовпадении (UX-08).

## Редактирование · вся модель

Кнопки — вкладка Model → Whole model → Action, кнопка «<Команда> (whole model)»; те же команды есть в ПКМ-меню (блок Whole model). Параметры — страницы Model → Whole model.

| Команда | Обработчик | Параметры (Model → Whole model) | Предпросмотр / итог | Тесты |
|---|---|---|---|---|
| Fill holes | `do_fill_holes_all` | `fill_all_max_spin` (диаметр, мм), `fill_all_trim_spin` (мм), `fill_all_fair_check`; защищённые контуры исключаются | Предпросмотр всех зашивок; итог с числом отверстий | `test_ui_wiring`, UI-сценарии |
| Close ends | `do_close_ends_all` | `close_all_end_spin` (длина продолжения 0–1000 мм), сглаживание кромки | Предпросмотр торцов; отдельные параметры от локального Close End | `test_ui_wiring`, UI-сценарии |
| Make wall | `do_make_wall_all` | `wall_all_spin` (толщина 0,1–1000 мм) | Предпросмотр оболочки стенки | `test_ui_wiring`, UI-сценарии |
| Poisson | `do_poisson` | Подтверждение полной перестройки (по умолчанию No), глубина по умолчанию | Блокируется при открытом предпросмотре; итог «Reconstructed …» | `test_ui_wiring` |
| Remove loose parts | `do_remove_loose_parts` | Явная команда «оставить только крупнейшую оболочку»; авторемонт удаляет мелкие фрагменты отдельно по порогу `fragment_spin` | Предпросмотр; Undo возвращает оболочки | `test_ui_wiring`, `test_repair_plan` |
| Smooth model | `do_smooth` | `smooth_combo`: Light (5) / Medium (10) / Strong (20) | Предпросмотр; сохраняет форму и размер | `test_ui_wiring` |
| Simplify | `do_decimate` | `simplify_spin` (цель в гранях) | Предпросмотр; итог с фактическим числом граней | `test_ui_wiring`, `test_core` |
| Remesh | `do_remesh` | `remesh_spin` (целевая длина ребра 0,05–100 мм) | Предпросмотр; итог с числом треугольников | `test_ui_wiring`, `test_core` |
| Cut by plane + cap | `do_plane_cut` | `plane_axis_combo` X/Y/Z, `plane_at_spin` (мм), `plane_keep_combo` Keep below / Keep above | Предпросмотр с крышкой; пустой результат (`The plane does not cross the mesh`) отклоняется | `test_ui_wiring`, `test_core` |
| Fix normals | `do_fix_normals` | — | Предпросмотр; согласование наружу | `test_ui_wiring`, `test_core` |
| Fix with MeshFix | `do_meshfix` | — | Предпросмотр; пересечения и топология | `test_ui_wiring`, `test_core` |
| Remove spikes | `do_remove_spikes` | — | Предпросмотр; «No spikes found» без изменений | `test_ui_wiring`, `test_core` |

## Редактирование · выделение

Локальные команды из `SEL_ACTION_LABELS` доступны в Inspector → Select → Selected faces и в ПКМ-меню (блок «Selection: N faces»). Параметры общие с командами всей модели.

| Команда | Обработчик | Параметры | Предпросмотр / итог | Тесты |
|---|---|---|---|---|
| Fill hole | `sel_fill` | `hole_size_spin`, `trim_spin`, `fair_check` | Предпросмотр локальной заплатки; область — выделенные грани | `test_ui_wiring`, UI-сценарии |
| Close end | `sel_close_end` | `close_end_spin` | Предпросмотр продолжения и крышки | `test_ui_wiring`, UI-сценарии |
| Make wall | `sel_make_wall` | `wall_spin` | Предпросмотр стенки из выделения | `test_ui_wiring`, UI-сценарии |
| Smooth selected | `sel_smooth` | `sel_smooth_combo` (5 / 10 / 20) | Предпросмотр; локальное сглаживание | `test_ui_wiring`, `test_core` |
| Simplify selected | `sel_simplify` | `simplify_spin` (доля от цели) | Предпросмотр; вне выделения не меняется | `test_ui_wiring`, `test_core` |
| Remesh selected | `sel_remesh` | `remesh_spin` | Предпросмотр; вне выделения не меняется | `test_ui_wiring`, `test_core` |
| Delete selected faces | `sel_delete` | — | Предпросмотр; итог «Deleted faces: N»; пустая маска блокирует запуск | `test_ui_wiring`, `test_core` |

## Преобразования · вся модель

Вкладка Model → Whole model → Action: Move, Rotate, Scale, Place on Ground. Все команды показывают предпросмотр и отменяемы; лицо и топология не меняются.

| Команда | Обработчик | Параметры | Поведение | Тесты |
|---|---|---|---|---|
| Move | `do_move` | `move_x_spin`, `move_y_spin`, `move_z_spin` (мм) | Сдвиг всех вершин на (X, Y, Z); нулевой сдвиг ничего не делает | `test_transform_mesh_move_rotate_scale`, `test_transform_commands_preview_and_apply` |
| Rotate | `do_rotate` | `rot_x_spin`, `rot_y_spin`, `rot_z_spin` (градусы) | Поворот вокруг центра габаритов, порядок X → Y → Z; нулевые углы ничего не делают | то же |
| Scale | `do_scale` | `scale_spin` (%, 1–10000) | Равномерное масштабирование вокруг центра габаритов; 100 % ничего не делает | то же |
| Place on base | `do_place` | — | Центр XY и нижняя точка Z = 0 (`core.place_on_bed`) | `test_ui_wiring` |

Ядро: `core.transform_mesh(mesh, offset, rotation, scale)` — конечные значения, масштаб > 0, иначе `ValueError`; фасеты и источник сохраняются.

## Выделение

| Команда | Где | Поведение |
|---|---|---|
| Brush (B), Box (R), Hole (H), Part (P) | Левая панель инструментов, независимо от вкладки инспектора | Заменить / Добавить / Вычесть; Ctrl добавляет, Alt вычитает; кисть с курсором-кругом и диаметром 4–120 px (`[` `]`, поле Brush в Select → Selection); рамка рисуется на экране; Esc откатывает жест |
| Select by feature (15 режимов `SMART_SELECTS`) | Inspector → Select → Selection | defects, holes, boundary, sharp, planar, planar_largest, front, outer, inner, rough, spikes, selfint, nonmanifold, shell_largest, shell_others |
| Clear / Invert / Undo Sel | Inspector → Select → Selection, ПКМ-меню | Меняют только маску; история маски отдельно от истории модели |
| Диагностика → Select / Show / Back to view | Inspector → Repair → Problems | Выделение проблемного участка без запуска обработки |
| Защита контуров | Inspector → Repair → Problems | Protect / Allow fixing (с подтверждением), Fill this contour, Re-check protection |

## Измерения и вид

| Команда | Где | Поведение |
|---|---|---|
| Distance / Angle / Diameter / Thickness / Clear | Inspector → Select → Measure | Точки по клику на поверхности; Thickness — луч внутрь по нормали грани (`core.ray_exit_distance`), подпись «approximate»; подписи и маркеры в сцене, сброс при смене модели |
| Fit view (F), Fit selection (Shift+F), Reset view | Inspector → Model → View; F / Shift+F | Вписать модель / выделение / исходный ракурс |
| Ortho, Ghost, Section (ось X/Y/Z, положение, Flip side, Show full) | Inspector → Model → View | Только отображение (clipping plane, прозрачность, проекция); метка «Section view» в статус-баре; геометрия и экспорт не меняются |
| Edges, Report, Show changes (отклонение) | Топбар (Show edges, Model report) / бар сравнения | Рёбра, отчёт диагностики, карта отклонений MF-06 с легендой |

## Осталось вне каталога

- Локальный Poisson — отдельная задача FR-4.2 (в каталоге не выводится как работающий элемент).
- Ручные проверки P0-ревью и приёмка U01–U18 — по [UI/UX-плану](ui-ux-plan.md), раздел 11.
