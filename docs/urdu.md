# Uncertainty Wire: Roman Urdu guide

**Masla:** AI agent aksar kehta hai "mujhe 90% yaqeen hai", lekin asal mein woh 70% dafa sahi hota hai. Aur jab teen agents ek hi model par bane hon, woh aksar ek jaisi ghalti karte hain, to teenon ka "haan" kehna teen alag gawahiyon jaisa nahi hota.

**Misaal:** teen log ek hi akhbar parh kar ek hi baat batayen, to woh teen gawah nahi, ek hi zariya hain.

**Yeh kya karta hai:**

- Har agent ke purane jawabon se us ka yaqeen theek karta hai (calibration), aur ek number ki jagah range deta hai.
- Kai agents ke jawab jodte waqt dekhta hai ke un ki ghaltiyan kitni milti julti hain, taake ek jaise agents ko do dafa na gina jaye.
- Faisla: yaqeen zyada ho to kaam karo, darmiyana ho to bade model se poochho, kam ho to insaan se poochho.
- Yaqeen ka standard message (JSON) jo MCP aur A2A dono mein chal sakta hai.
- Waqt ke sath agar kisi agent ka yaqeen bigar jaye to alert.

**Chalane ka tareeqa:** `python wire_cli.py calibrate history.csv` (columns: agent, confidence, correct), phir `python wire_cli.py combine claims.json --calibrators out/calibrators.json`.
