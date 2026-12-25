const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, LevelFormat, AlignmentType } = require('docx');
const F = { ascii: "Microsoft JhengHei", hAnsi: "Microsoft JhengHei", eastAsia: "Microsoft JhengHei", cs: "Microsoft JhengHei" };

// 支援 **粗體** 與 `程式碼`
function runs(text) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: F }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: F }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: { ascii: "Consolas", hAnsi: "Consolas", eastAsia: "Microsoft JhengHei" } }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: F }));
  return out;
}
const P = t => new Paragraph({ children: runs(t), spacing: { after: 120, line: 360 } });
const B = t => new Paragraph({ children: runs(t), numbering: { reference: "b", level: 0 }, spacing: { after: 100, line: 360 } });
const H = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: F })] });

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "RQ2 能力特化程度｜心得", font: F })] }),

  H("學習收穫"),
  P("我這學期修過系上的資料探勘課，pandas 和 matplotlib 原本就會用。這次比較大的收穫在一些以前沒注意過的細節："),
  B("**讀檔預設值會改掉資料。**這是最讓我意外的。`Type 2` 用字串 \"N/A\" 表示沒有第二屬性，用 pandas 預設讀法會被轉成 NaN，386 筆單屬性資料等於全部變成缺失值。改用 `keep_default_na=False` 才讀對。以後讀完資料，我會先確認內容和檔案裡寫的是否一致。"),
  B("**ddof 的差別。**母體標準差（ddof=0）和樣本標準差（ddof=1）會讓 SI 整體差約 1.1 倍，岩石從 0.374 變成 0.410。所以報告裡一定要寫明用哪一種。"),
  B("**雙屬性展開後，全體基準要用原始列。**展開後有 1214 筆，但算全體平均要用原本的 800 筆，否則雙屬性的寶可夢會被重複加權。"),
  B("**視覺化方面，**箱型圖最能回答我的問題。依平均，岩石的特化程度第 1；依中位數卻是鋼第 1。對照箱型圖才看出，岩石組沒有特別突出的極端值，而是上半部有好幾隻 SI 在 0.57–0.70 之間的寶可夢，讓平均略高於中位數。我原本以為是全資料 SI 最高的壺壺拉高了岩石的平均，但整合時組員指出壺壺的主屬性是蟲，基準版本依主屬性分組，壺壺其實算在蟲組。這提醒我，解讀分組結果前要先確認每個個體被分到哪一組。"),

  H("問題與解決"),
  B("**最卡的是「特殊形態」要怎麼定義。**資料裡的形態名稱很雜，用「Form 不是 Base」來判斷，會連一些本體形態都算進去。最後我回到定義本身：Mega 進化和原始回歸本來就是特殊形態，所以只排除這兩類。"),
  B("**能力完全相同的形態（例如洛托姆的家電形態）是否合併，**我照建議選擇不合併，只做標記。"),
  B("**在 Colab 重跑時一直出錯。**先是忘了上傳資料檔；接著因為從中間開始執行，出現「變數找不到」的錯誤，才知道 notebook 必須從第一格依序執行。後來發現共用筆記本不能一次執行全部，就改用「在雲端硬碟中儲存副本」，在自己的副本裡練習。中途還不小心改到組員共用的版本，最後用修訂版本記錄還原回來。"),

  H("AI 協作經驗"),
  B("**程式主要由 AI 產生，這是它幫助最大的地方。**要算什麼、怎麼分組、用哪些數字核對，是我先訂好的，AI 再照著寫。"),
  B("**AI 的建議不一定能直接用。**例如它曾建議「每個圖鑑編號只留第一筆」，我沒有照做，因為同一個編號可能是不同形態。像妙蛙花有一般型和 Mega 型，只留一筆就會把 Mega 型刪掉。"),
  B("**我確認了 notebook 的輸出，**17 項核對基準全部一致。"),
  B("**我也在 Colab 上自己改程式測試。**把 SI 的 ddof 改成 1，岩石變成 0.410，程式在核對處自動停下。把 TAI 的全體基準改用展開後的資料，飛行的速度 TAI 從 126.52 變成 125.12，手算核對馬上抓出不一致。這讓我理解到，有些錯誤不會讓程式當掉，卻會悄悄讓數字變錯，事先設好核對基準才抓得到。"),
  B("**我的體會是：**AI 很快，也比我想像中可靠，但要有自己的核對基準才敢用，而且自己要看得懂程式，才能判斷結果對不對。"),

  H("改進與延伸"),
  P("如果有更多時間，我想自己重寫一部分程式，例如 SI 計算和樣本版本函式，不只是讀懂和修改，而是能獨立寫出來，並用同一套核對基準檢查自己寫的版本。"),
];

const doc = new Document({
  styles: {
    default: { document: { run: { font: F, size: 24 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: F, size: 36, bold: true }, paragraph: { spacing: { before: 0, after: 240 }, alignment: AlignmentType.CENTER, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", run: { font: F, size: 28, bold: true, color: "2C4F7C" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 280 } } } }] }] },
  sections: [{ properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children: body }],
});
Packer.toBuffer(doc).then(b => fs.writeFileSync("RQ2_心得_v2.docx", b));
