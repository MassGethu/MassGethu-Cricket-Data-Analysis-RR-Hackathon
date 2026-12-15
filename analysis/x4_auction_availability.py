"""External check X4: who could RR actually buy at the IPL 2027 auction?

Public information only (player names), typed in from news reports. No supplied data is sent anywhere.
  - IPL 2027 retentions (deadline 17 Nov 2026), incl. trades, from CricTracker (published 18 Nov 2026):
    https://www.crictracker.com/cricket-appeal/ipl-2027-retentions-full-list-of-players-retained-released-trades-for-all-10-teams-ahead-of-auction-1456/
    cross-checked against https://auction-tracker-ten.vercel.app/retention (same lists, trades excluded).
    These are media reports, not an official BCCI release.
  - IPL retirements: Wikipedia "List of 2026 Indian Premier League personnel changes" (Ashwin 27 Aug 2025,
    Russell 30 Nov 2025, Mohit Sharma 3 Dec 2025) and CricTracker (MS Dhoni, Nov 2026).
Country = team the player represented in supplied T20I matches (A-team / IPL only -> unknown).

Writes outputs/phase5/availability.csv (every rated player) and 04_availability.md.
Run: .venv/bin/python analysis/x4_auction_availability.py
"""
import difflib
import re

import pandas as pd

from common import OUT, load, out_dir

RETAINED = {
    "CSK": "Ruturaj Gaikwad, Sanju Samson, Ayush Mhatre, Urvil Patel, Dewald Brevis, Shivam Dube, Kartik Sharma, Sarfaraz Khan, Rahul Chahar, Noor Ahmad, Shreyas Gopal, Anshul Kamboj, Mukesh Choudhary, Gurjapneet Singh, Ramakrishna Ghosh, Jamie Overton, Akeal Hosein, Liam Livingstone, Jack Edwards",
    "MI": "Rohit Sharma, Suryakumar Yadav, Jasprit Bumrah, Tilak Varma, Naman Dhir, Ryan Rickelton, Sherfane Rutherford, Quinton de Kock, Corbin Bosch, Will Jacks, Shardul Thakur, Raj Bawa, Mitchell Santner, Ashwani Kumar, Raghu Sharma, Arshdeep Singh",
    "DC": "Axar Patel, KL Rahul, Prithvi Shaw, Sameer Rizvi, Ashutosh Sharma, Tristan Stubbs, David Miller, Lungi Ngidi, Mukesh Kumar, Auqib Nabi, Vipraj Nigam, Madhav Tiwari, Tripurana Vijay, Kyle Jamieson, Rishabh Pant, Zeeshan Ansari",
    "LSG": "Mitchell Marsh, Aiden Markram, Nicholas Pooran, Josh Inglis, Ayush Badoni, Abdul Samad, Mukul Choudhary, Akshat Raghuvanshi, Himmat Singh, Shahbaz Ahmed, Digvesh Rathi, Prince Yadav, Mohsin Khan, Mayank Yadav, Akash Singh, Arjun Tendulkar, Kuldeep Yadav, Sam Curran",
    "PBKS": "Shreyas Iyer, Priyansh Arya, Prabhsimran Singh, Shashank Singh, Musheer Khan, Vishnu Vinod, Cooper Connolly, Marcus Stoinis, Azmatullah Omarzai, Marco Jansen, Suryansh Shedge, Xavier Bartlett, Ben Dwarshuis, Yash Thakur, Vijaykumar Vyshak, Yuzvendra Chahal, Harpreet Brar, Harnoor Singh, Hardik Pandya",
    "RR": "Riyan Parag, Yashasvi Jaiswal, Vaibhav Sooryavanshi, Dhruv Jurel, Shubham Dubey, Aman Rao, Lhuan-dre Pretorius, Donovan Ferreira, Dasun Shanaka, Ravindra Jadeja, Ravi Bishnoi, Yashraj Punja, Nandre Burger, Jofra Archer, Brijesh Sharma, Sandeep Sharma, Sushant Mishra, Mohammed Shami, Manimaran Siddharth",
    "SRH": "Pat Cummins, Abhishek Sharma, Ishan Kishan, Salil Arora, Aniket Verma, Smaran Ravichandran, Heinrich Klaasen, Nitish Kumar Reddy, Eshan Malinga, Brydon Carse, Praful Hinge, Sakib Hussain, Harsh Dubey, Shivang Kumar, Krains Fuletra, T Natarajan, Khaleel Ahmed, Nathan Ellis",
    "RCB": "Rajat Patidar, Virat Kohli, Phil Salt, Devdutt Padikkal, Jitesh Sharma, Tim David, Krunal Pandya, Romario Shepherd, Josh Hazlewood, Bhuvneshwar Kumar, Suyash Sharma, Abhinandan Singh, Rasikh Salam, Venkatesh Iyer, Jacob Duffy, Jordan Cox, Vicky Ostwal, Kanishk Chouhan, Yash Dayal, Nuwan Thushara",
    "GT": "Shubman Gill, Sai Sudharsan, Rahul Tewatia, Kumar Kushagra, Anuj Rawat, Jos Buttler, Tom Banton, Glenn Phillips, Washington Sundar, Sai Kishore, Manav Suthar, Rashid Khan, Jayant Yadav, Jason Holder, Kagiso Rabada, Mohammed Siraj, Prasidh Krishna, Gurnoor Brar, Ashok Sharma, Arshad Khan, Prithvi Raj Yarra, Nishant Sindhu, Harshal Patel",
    "KKR": "Cameron Green, Sunil Narine, Rinku Singh, Varun Chakravarthy, Harshit Rana, Finn Allen, Manish Pandey, Rovman Powell, Angkrish Raghuvanshi, Ramandeep Singh, Tim Seifert, Sarthak Ranjan, Anukul Roy, Vaibhav Arora, Saurabh Dubey, Kartik Tyagi, Prashant Solanki",
}
RETIRED_IPL = {"Ravichandran Ashwin": "IPL retirement 27 Aug 2025", "Andre Russell": "IPL retirement 30 Nov 2025",
               "Mohit Sharma": "IPL retirement 3 Dec 2025", "MS Dhoni": "IPL playing retirement Nov 2026",
               "Faf du Plessis": "IPL retirement 29 Nov 2025"}   # found in the shortlist check, 18 Nov 2026
# Known spelling differences between news reports and the supplied data (checked by hand).
ALIAS = {"vaibhavsuryavanshi": "vaibhavsooryavanshi", "smaranravichandran": "ravichandransmaran",
         "msdhoni": "mahendrasinghdhoni", "tilakvarma": "nambooritilakvarma", "klrahul": "lokeshrahul",
         "patcummins": "patrickcummins", "nitishkumarreddy": "nitishreddy", "vijaykumarvyshak": "vyshakkumar",
         "harnoorsingh": "harnoorpannu", "amanrao": "amanraoperala", "prithvirajyarra": "yarraprithviraj",
         "nishantsindhu": "nishantkumarsindhu", "willjacks": "williamjacks"}
EXCLUDE_COUNTRIES: list[str] = []   # P22b (2026-11-18): countries no longer excluded; was ["Pakistan", "Bangladesh"]
L: list[str] = []


def say(s=""):
    print(s)
    L.append(str(s))


def key(n):
    return re.sub(r"[^a-z]", "", n.lower())


def country():
    m = load("mapping").merge(load("competitions")[["comp_id", "match_format"]], on="comp_id")
    t = m[m.match_format == "T20I"].groupby("player_id").team_name.agg(lambda x: x.mode().iat[0])
    # players without T20Is: use their A-team (e.g. "Pakistan A" -> Pakistan)
    a = m[m.team_name.str.endswith(" A")].groupby("player_id").team_name.agg(lambda x: x.mode().iat[0][:-2])
    return t.combine_first(a)


def matcher(ours):
    """Map a public name to our player_id: exact key, alias, then close spelling (reported for review).
    Some names belong to two players (e.g. Rashid Khan, Abdul Samad, Haider Ali): IPL lists refer to
    the one who has played in the IPL, so prefer that player_id."""
    m = load("mapping")
    ipl = set(m.loc[m.comp_name.str.startswith("IPL"), "player_id"])
    by_key = {}
    for pid, n in ours.items():
        by_key.setdefault(key(n), []).append(pid)
    keys = list(by_key)

    def pick(k):
        ids = by_key[k]
        return next((i for i in ids if i in ipl), ids[0])

    def find(name):
        k = ALIAS.get(key(name), key(name))
        if k in by_key:
            return pick(k), "exact" if len(by_key[k]) == 1 else f"exact, {len(by_key[k])} players share name -> IPL one"
        close = difflib.get_close_matches(k, keys, n=1, cutoff=0.85)
        return (pick(close[0]), f"close: {ours[pick(close[0])]}") if close else (None, "not in data")
    return find


def main():
    out = out_dir("phase5")
    names = load("mapping").drop_duplicates("player_id").set_index("player_id").player_name
    find = matcher(names.to_dict())
    rows, review = [], []
    for team, lst in RETAINED.items():
        for n in [x.strip() for x in lst.split(",")]:
            pid, how = find(n)
            review.append((n, team, how))
            if pid is not None:
                rows.append((pid, "RR already has" if team == "RR" else f"retained by {team}"))
    for n, why in RETIRED_IPL.items():
        pid, how = find(n)
        review.append((n, "retired", how))
        if pid is not None:
            rows.append((pid, why))
    st = pd.DataFrame(rows, columns=["pid", "status"]).drop_duplicates("pid").set_index("pid").status

    rated = []
    for kind in ["main_batters", "main_bowlers", "watch_batters", "watch_bowlers"]:
        f = pd.read_csv(OUT / "phase5" / f"{kind}.csv", index_col=0)
        rated.append(pd.DataFrame({"list": kind}, index=f.index))
    a = pd.concat(rated)
    a["name"] = a.index.map(names)
    a["country"] = a.index.map(country()).fillna("unknown (no T20I)")
    a["status"] = a.index.map(st).fillna("available (released / not in an IPL squad)")
    a.loc[a.country.eq("Pakistan") & a.status.str.startswith("available"), "status"] = \
        "Pakistan player (not picked at IPL auctions since 2009)"
    # Bangladesh: 7 players registered for the 2027 auction (BCB, Nov 2026) but the BCCI made KKR release
    # Mustafizur in 2026 and has not clarified; outlookindia.com / prothomalo.com reports.
    a["risk"] = ""
    a.loc[a.country.eq("Bangladesh") & a.status.str.startswith("available"), "risk"] = \
        "Bangladesh: registered, but BCCI-BCB uncertainty (Mustafizur released on BCCI instruction 2026)"
    # P22/P22b (user, 2026-11-18): exclude players retired from the IPL only (country exclusion dropped in P22b).
    a["exclude"] = ""
    a.loc[a.index.isin(st[st.str.contains("retirement")].index), "exclude"] = "retired (IPL)"
    m = a.country.isin(EXCLUDE_COUNTRIES).to_numpy()
    a.loc[m, "exclude"] = (a.country[m] + " player").to_numpy()
    a.index.name = "pid"
    a.to_csv(out / "availability.csv")

    say("# Auction availability check (IPL 2027)\n")
    say("Name matching of public lists to our data (anything not 'exact' was reviewed):\n```")
    rv = pd.DataFrame(review, columns=["public name", "team", "match"])
    say(rv[rv["match"] != "exact"].to_string(index=False) + "\n```")
    say(f"Public names matched: {(rv['match'] != 'not in data').sum()} of {len(rv)} "
        "(unmatched = players with no supplied data, so they are not rated anyway).\n")
    for kind in a.list.unique():
        say(f"## {kind}\n```\n" + a[a.list == kind].status.str.replace(r"retained by \w+", "retained by another team", regex=True)
            .value_counts().to_string() + "\n```")
    top30_effect(a)
    (out / "04_availability.md").write_text("\n".join(L))


def top30_effect(a):
    """Top 40 by rule-adjusted WPA per match (method F with rules) after the P22 exclusions."""
    import p5_03_wpa_rules as p3
    s = p3.balls()
    for side, f in [("bat", "main_batters"), ("bowl", "main_bowlers")]:
        ids = pd.read_csv(OUT / "phase5" / f"{f}.csv", index_col=0).index
        g = p3.per_match(s, side)
        p = p3.per_player(g[g.pid.isin(ids)]).loc[ids].sort_values("F_rules", ascending=False)
        b = a[a.list == f]
        t = pd.DataFrame({"name": p.index.map(b.name), "F_rules": p.F_rules.round(2), "country": p.index.map(b.country),
                          "exclude": p.index.map(b.exclude)}, index=p.index)
        t["old_rank"] = range(1, len(t) + 1)
        say(f"\n## {f}: excluded by P22\n```\n" + t[t.exclude != ""].to_string() + "\n```")
        k = t[t.exclude == ""].drop(columns="exclude").head(40)
        k.index = range(1, len(k) + 1)
        say(f"\n## {f}: top 40 by F with rules after exclusions ({(t.exclude == '').sum()} players left)\n```\n"
            + k.to_string() + "\n```")


if __name__ == "__main__":
    main()
