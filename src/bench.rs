// Quick render benchmark: build a transcript like a real session and time draws.
#[cfg(test)]
mod tests {
    use crate::app::App;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    #[test]
    #[ignore]
    fn bench_render() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        // A meaty transcript: prose, code blocks, tables, shell results.
        for i in 0..30 {
            app.transcript.push(crate::ui::Item::Assistant(format!(
                "## Section {i}\n\nSome prose explaining the {i}th part with `inline code`.\n\n```rust\nfn f{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- bullet {i}\n- another line of prose here"
            )));
            app.transcript.push(crate::ui::Item::ToolCall {
                name: "shell".to_string(),
                arguments: "command: cargo test --release".to_string(),
                collapsed: false,
            });
            app.transcript.push(crate::ui::Item::ToolResult {
                name: "shell".to_string(),
                output: (0..200).map(|j| format!("line {j}")).collect::<Vec<_>>().join("\n"),
                expanded: false,
            });
        }
        app.show_tool_results = true;
        let mut term = Terminal::new(TestBackend::new(150, 40)).unwrap();
        // Warm the cache.
        term.draw(|f| { crate::ui::render(f, &mut app); }).unwrap();

        // Baseline: empty draws (no render) — isolates ratatui draw/diff cost.
        let start = std::time::Instant::now();
        for _ in 0..20 {
            term.draw(|_f| {}).unwrap();
        }
        let empty = start.elapsed();

        // Time 20 steady draws (cache hits, like typing/selection).
        let start = std::time::Instant::now();
        for _ in 0..20 {
            term.draw(|f| { crate::ui::render(f, &mut app); }).unwrap();
        }
        let steady = start.elapsed();

        // Same renders at a tiny viewport: separates viewport-proportional
        // cost from fixed cost.
        let mut small = Terminal::new(TestBackend::new(150, 5)).unwrap();
        let start = std::time::Instant::now();
        for _ in 0..20 {
            small.draw(|f| { crate::ui::render(f, &mut app); }).unwrap();
        }
        let steady_small = start.elapsed();

        // Time 20 draws that each mutate one item (like a streaming delta).
        let start = std::time::Instant::now();
        for k in 0..20 {
            if let Some(crate::ui::Item::Assistant(s)) = app.transcript.get_mut(3) {
                s.push('x');
                let _ = k;
            }
            term.draw(|f| { crate::ui::render(f, &mut app); }).unwrap();
        }
        let mutated = start.elapsed();

        // Time 20 full rebuilds (cache invalidated every time).
        let start = std::time::Instant::now();
        for _ in 0..20 {
            app.transcript.push(crate::ui::Item::Info(String::new()));
            term.draw(|f| { crate::ui::render(f, &mut app); }).unwrap();
        }
        let rebuild = start.elapsed();

        println!("empty    (20 draws):  {empty:?}");
        println!("steady (20 draws):  {steady:?}");
        println!("steady small (20):  {steady_small:?}");
        println!("mutated (20 draws): {mutated:?}");
        println!("rebuild  (20 draws): {rebuild:?}");
    }
}
