"""
Sample dataset generator for testing.
Replace data/tweets.csv with your real election tweet dataset.
"""

import pandas as pd
import numpy as np
import os

SAMPLE_TWEETS = [
    # Positive
    ("The LDP has done a great job managing the economy this year!", "positive"),
    ("I fully support the Liberal Democratic Party policies on trade!", "positive"),
    ("Great leadership shown during the election campaign.", "positive"),
    ("The candidate's speech was inspiring and full of hope.", "positive"),
    ("I'm proud to vote for a party that supports growth.", "positive"),
    ("Excellent work by the ruling party on infrastructure.", "positive"),
    ("The government has shown strong commitment to the people.", "positive"),
    ("Optimistic about Japan's future under this leadership!", "positive"),
    ("Voted today — proud to support stable governance!", "positive"),
    ("The manifesto is clear and actionable. Big thumbs up!", "positive"),
    ("Impressed by the candidate's stance on climate policy.", "positive"),
    ("Finally a party that listens to the working class.", "positive"),
    ("The debate was won convincingly by the LDP today.", "positive"),
    ("Great momentum going into election day!", "positive"),
    ("I believe this administration will bring real change.", "positive"),

    # Negative
    ("The LDP has failed us again with empty promises.", "negative"),
    ("Disgusted by the corruption scandals in the ruling party.", "negative"),
    ("Another election, another disappointment from the government.", "negative"),
    ("They don't care about ordinary citizens at all!", "negative"),
    ("Broken promises and wasted tax money — time for change!", "negative"),
    ("The economy is suffering under this administration.", "negative"),
    ("This candidate has no real plan for the future.", "negative"),
    ("Tired of the same politicians making the same mistakes.", "negative"),
    ("The LDP only cares about big corporations, not people.", "negative"),
    ("Anti-LDP sentiments rising sharply after the scandal.", "negative"),
    ("Voting against the ruling party after years of failure.", "negative"),
    ("The debate exposed how out-of-touch the party leaders are.", "negative"),
    ("Tax hikes while they enjoy lavish perks — shameful!", "negative"),
    ("No vision, no accountability. Time to vote them out.", "negative"),
    ("They lied about education reform and nothing changed.", "negative"),

    # Neutral
    ("The election results will be announced tomorrow.", "neutral"),
    ("Today is election day in Japan.", "neutral"),
    ("The LDP is one of the major political parties in Japan.", "neutral"),
    ("Polling stations close at 8pm tonight.", "neutral"),
    ("Both candidates discussed their policies during the debate.", "neutral"),
    ("Voter turnout statistics will be released after counting.", "neutral"),
    ("The House of Representatives election takes place every 4 years.", "neutral"),
    ("Multiple parties are contesting in the 2021 election.", "neutral"),
    ("Campaign ads have been running throughout the week.", "neutral"),
    ("Exit polls suggest a close race in several districts.", "neutral"),
    ("Political analysts offer varying predictions for the outcome.", "neutral"),
    ("The election commission confirmed all polling stations are open.", "neutral"),
    ("Several candidates held rallies in major cities today.", "neutral"),
    ("The ballots are being counted across the country.", "neutral"),
    ("There are 465 seats in the House of Representatives.", "neutral"),
]


def generate_sample_dataset(n_samples: int = 300, output_path: str = "data/sample_tweets.csv"):
    """Generate a synthetic sample dataset for testing."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    np.random.seed(42)
    rows = []
    for i in range(n_samples):
        base = SAMPLE_TWEETS[i % len(SAMPLE_TWEETS)]
        tweet_id = 1000000 + i
        rows.append({
            "tweet_id": tweet_id,
            "text": base[0],
            "label": base[1],
            "timestamp": f"2021-10-{(i % 30) + 1:02d} {(i % 24):02d}:00:00",
            "user_id": f"user_{np.random.randint(1000, 9999)}",
            "retweet_count": np.random.randint(0, 100),
            "like_count": np.random.randint(0, 500),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"[Dataset] Sample dataset saved to '{output_path}' ({len(df)} rows)")
    print(f"[Dataset] Label distribution:\n{df['label'].value_counts()}")
    return df


if __name__ == "__main__":
    generate_sample_dataset()
