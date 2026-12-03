# 元プロジェクトと変更の所在

- 元プロジェクト: [nfteague/open-reel](https://github.com/nfteague/open-reel)
- 取得したコミット: `227cd069f7e1ed19bffe480cb79e05212e9bf0a3`
- 元のライセンス: GPL-3.0-or-later。`LICENSE` と元著作権表示を維持しています。
- この改修版: **OpenReel JP 0.2.0**。2026-12-03作成。

元の動画読込・Gemini解析・FFmpeg書き出しという構成を引き継ぎ、日本語・無言映像・主題との関係・出来事の完結を中心にした処理を `src/openreel/studio/` に追加しました。上流のCLIとAPIは比較・互換用に残しています。日本語版の入口は `openreel-jp` です。

主な追加: 全時間帯の探索と全体要約、候補の詳細確認、準備/動作/結果の根拠、全景保持、完成動画の再確認、API呼出上限、保存済み工程からの再開、日本語UI、Windows起動スクリプト。

元のREADMEは `README.upstream.md` に保管しています。変更を配布する際にもGPLの条件と著作権表示を維持してください。
