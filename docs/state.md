# MeshFix · состояние проекта

Сводка по этапу MF-12, коммит 649bbf7. Для текущих изменений проверь рабочее дерево. [История, замеры и подводные камни](history.md) сохранены целиком, включая старые планы и результаты отдельных запусков.

## Ядро и реальные сканы

[План ремонта и приёмка T01–T19](repair-plan.md) · [Требования FR и NFR](requirements.md)

- [x] MF-01–05. Диагностика, распознавание и защита отверстий, согласование команд.
- [x] MF-06–09. Контроль отклонений, откат, очистка, сглаживание и упрощение.
- [x] MF-10–12. Заплатки, пересечения, профилирование и кэширование реализованы. На этом этапе зафиксировано 254 успешных теста.
- [ ] Приёмка на реальных сканах. На воздуховоде Kawasaki классификатор не нашёл функциональных отверстий среди 175 границ. Проверить крупные контуры, защиту патрубков и изменение числа самопересечений на текущей версии.
- [ ] NFR-4 не достигнут. На 1 млн граней зафиксировано 98,1 с и 3,33 ГБ при ориентире 30 с и 2 ГБ. Сравнение в artifacts/mf12.json и artifacts/mf12_base.json, стенд benchmarks/mf12.py.

## AI и автоматический ремонт

- [ ] Живой eval GLM-4.7-Flash по реальному скану Kawasaki (21.12, `ai_eval --real-only`): FAIL за 1394 с, 3 раунда — отверстия 0→0, дефекты 132→132, watertight False→False, шипы 3→0, самопересечения 28→26; применены Auto Repair (holes ≤ 7 mm) и Remove Spikes; откачены Auto Repair (holes ≤ 6 mm): no progress: geometry unchanged и Fix with MeshFix: result is not watertight. Вывод модели: авторемонт не закрыл дыры из-за самопересечений/невалидных границ. Синтетические кейсы из прогона убраны по решению пользователя (`--real-only`). В `ai_eval.py`: stdout в UTF-8, JSON пишется после каждого кейса.
- [ ] Проработать smart_repair для крупных пропусков. Учитывать назначение контура и решение пользователя, сохранять спорные отверстия. Подробности в архиве по словам smart_repair и Kawasaki.

## Интерфейс и поставка

Планы по доработкам UI удалены по решению пользователя 21.12 (`ui-ux-plan.md`, `ui-feature-review.md`, `ui-command-catalog.md`), новый план — [UI-2](ui-plan.md). [Прототип MeshFix Studio](../prototypes/meshfix-studio.html) сохранён. Приложение остаётся на английском.

Текущее состояние (факты рабочего дерева, 21.12): старая раскладка с новыми инструментами («Старый вид, новые инструменты») — топбар внутри вида, инспектор слева, вкладки File / Repair / Select / Model / History / Log, AUTO REPAIR в Repair; баннер прогресса под топбаром, AI-ассистент в подвале, отчёт о модели оверлеем; Problems (список проблем, защита контуров через `RepairPolicy.protected_loops`), Measure, View (Ortho/Ghost/Section/Reset), Brush size, Transform Move/Rotate/Scale, ПКМ-меню, плавающий AI-оверлей; состояние документа и история (`src/meshfix/ui_state.py`), версионированные настройки (`src/meshfix/settings.py`), проблемы (`src/meshfix/problems.py`), сравнение Before/After с картой отклонений, доступность (F1, Esc/Enter в полях, дроби с точкой и запятой).

- [x] Exe после возврата старой раскладки (21.12): `dist/meshfix.exe` 217 186 855 байт, SHA256 `aa122798…1f8f`, скопирован на рабочий стол; smoke-тест без Python на PATH: окно «meshfix - meshfix_exe_smoke.stl» за 10.1 с, отвечает, 397 МБ, закрывается. Полный прогон — 329 OK (`meshfix_tests_full17.log`).
- [x] UI-2, шаги 1–2 (21.12): инспектор перенесён в левую часть `splitter` (первым виджетом, `tool_strip` остаётся левее); шапка панели — «meshfix» и имя модели в одну строку с эллипсисом по центру (`ElidedLabel`), маркер «•» при изменениях, полный путь в подсказке; подсказка «No model loaded…» вынесена в пустую сцену (`empty_hint`).
- [x] UI-2, шаги 3–4 (21.12): вкладка File первой (Open Model…, Save STL…, Recent files до 5 в `files/recent` с Clear recent, Close model, Exit); Open/Save убраны из топбара; при загрузке модели активна вкладка Repair, без модели — File. Отчёт по модели остался оверлеем сверху справа поверх сцены (тест «геометрия сцены не меняется»). Тесты `test_file_tab_lists_actions_and_recent_files`, `test_close_model_returns_to_file_tab_and_clears_scene`, `test_report_overlay_floats_over_scene_without_resizing_it`, в `test_settings` — recent files; `tests.test_settings` + `tests.test_ui_wiring` — 57 OK.
- [x] UI-2, шаг 5 (21.12): AI-ассистент встроен в подвал под сценой и инспектором (`self.footer`/`self.ai_panel`, `#aipanel` с верхней границей); по умолчанию свёрнут (миграция настроек v1→v2 сбрасывает `ui/sections/ai_assistant` в False); оверлейные методы `_position_ai_overlay`/`_relayout_ai` удалены. Развёрнутый подвал сдвигает сцену вверх, не перекрывая её. Тесты `test_ai_panel_lives_in_footer_collapsed_by_default`, `test_v1_collapses_ai_section_once`; `tests.test_settings` + `tests.test_ui_wiring` — 58 OK.
- [x] UI-2, шаг 6 (21.12): баннер хода операции стоит под топбаром во всю ширину вида (`busy_frame` вставлен на позицию 1 в `view_layout`, из подвала вида убран): имя операции, этап, процент или бегущая полоса, прошедшее время, Cancel. После завершения 3,5 с показывает итог («Analysis done: Watertight»/«needs attention», «Repairing model — finished», «Cancelled», «Error: …») и скрывается; те же этапы идут в статус-бар (`Working: … — этап…`, `Analyzing model — этап…`). `core.diagnose` и `core.repair` принимают `progress(fraction, stage)`, `Worker` получил сигнал `progress` и `report`; операции без колбэка показывают неопределённый прогресс. Тесты `test_diagnose_and_repair_report_progress` (`test_core` — 60 OK), `test_progress_banner_tracks_stage_percent_and_summary`, `test_progress_banner_reports_analysis_stages_and_indeterminate_ops`, `test_progress_banner_shows_cancel_and_error_results`; `tests.test_settings` + `tests.test_ui_wiring` — 61 OK.

## Следующий шаг

[UI-2](ui-plan.md) утверждён 21.12 (коммит 2295460), шаги 1–6 сделаны; следующий — шаг 7, тема в духе Bambu Studio и круглые стрелки истории. Ручная визуальная приёмка на реальном дисплее и живой прогон AI с LLM — за пользователем. Для ядра — воспроизвести ошибки на размеченном скане до изменения классификатора.
