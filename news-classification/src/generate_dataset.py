"""
generate_dataset.py
Generates a synthetic but realistic News Category Classification dataset.
Categories: business, sports, technology, entertainment, politics, health

Each article is built by combining category-specific templates, entities,
and vocabulary so that the resulting text has realistic class-discriminative
signal for an NLP classification pipeline.
"""

import random
import csv
import os

random.seed(42)

CATEGORIES = ["business", "sports", "technology", "entertainment", "politics", "health"]

VOCAB = {
    "business": {
        "subjects": ["The stock market", "Wall Street", "The Federal Reserve", "The company's quarterly earnings",
                      "Global oil prices", "The merger between the two firms", "Inflation rates",
                      "The startup's valuation", "Consumer spending", "The central bank's interest rate decision"],
        "verbs": ["surged", "plummeted", "stabilized", "rose sharply", "fell amid uncertainty",
                  "remained steady", "beat analyst expectations", "missed forecasts", "rallied", "declined"],
        "extras": ["after the latest earnings report", "due to rising inflation concerns",
                   "as investors reacted to the news", "amid global economic uncertainty",
                   "following the central bank's announcement", "driven by strong consumer demand",
                   "as supply chain issues continue", "according to market analysts",
                   "in early trading on Monday", "after a volatile week for global markets"],
        "entities": ["Goldman Sachs", "JPMorgan", "the NYSE", "NASDAQ", "Tesla", "Amazon", "the IMF", "the World Bank"]
    },
    "sports": {
        "subjects": ["The national football team", "The star striker", "The basketball franchise",
                     "The tennis champion", "The Olympic committee", "The cricket squad",
                     "The defending champions", "The young midfielder", "The marathon runner",
                     "The coaching staff"],
        "verbs": ["secured a thrilling victory", "suffered a narrow defeat", "advanced to the finals",
                  "broke the world record", "announced a new signing", "celebrated the championship win",
                  "faced a tough opponent", "clinched the title", "was forced into a draw",
                  "qualified for the next round"],
        "extras": ["after a dramatic final match", "in front of a sold-out stadium",
                   "following months of intense training", "ahead of the upcoming season",
                   "in the closing minutes of the game", "after recovering from injury",
                   "as fans celebrated late into the night", "in a historic performance",
                   "during the international tournament", "with the score finishing in dramatic fashion"],
        "entities": ["Manchester United", "the Lakers", "the World Cup", "the Olympics", "Real Madrid", "the NBA finals", "Wimbledon", "the Premier League"]
    },
    "technology": {
        "subjects": ["The tech giant", "A new smartphone model", "The artificial intelligence startup",
                     "Researchers at the lab", "The latest software update", "The social media platform",
                     "A breakthrough in quantum computing", "The electric vehicle company",
                     "The cybersecurity firm", "The cloud computing provider"],
        "verbs": ["unveiled a new product", "announced a major upgrade", "raised a new funding round",
                  "reported a data breach", "launched an innovative feature", "faced regulatory scrutiny",
                  "achieved a significant milestone", "released an open-source tool",
                  "partnered with a leading university", "warned users about a security flaw"],
        "extras": ["during the annual developer conference", "according to a company spokesperson",
                   "as part of its expansion strategy", "following months of research",
                   "amid growing competition in the industry", "to improve user privacy",
                   "in a statement released on Tuesday", "as demand for AI tools grows",
                   "after extensive beta testing", "to comply with new regulations"],
        "entities": ["Google", "Apple", "Microsoft", "OpenAI", "Meta", "Samsung", "Nvidia", "Amazon Web Services"]
    },
    "entertainment": {
        "subjects": ["The award-winning actor", "The pop sensation", "The blockbuster film",
                     "The streaming series", "The film director", "The music festival",
                     "The celebrity couple", "The reality show", "The animated movie",
                     "The Broadway production"],
        "verbs": ["announced a world tour", "topped the box office", "received critical acclaim",
                  "sparked controversy online", "won a major award", "released a surprise album",
                  "confirmed a new season", "broke streaming records", "premiered to packed theaters",
                  "delayed its release date"],
        "extras": ["ahead of the award ceremony", "according to industry insiders",
                   "much to the delight of fans", "after months of anticipation",
                   "during a surprise announcement", "on social media this week",
                   "in an exclusive interview", "as critics praised the performance",
                   "drawing massive crowds", "setting a new industry record"],
        "entities": ["Hollywood", "Netflix", "the Grammy Awards", "the Oscars", "Disney", "the Cannes Film Festival", "Spotify", "HBO"]
    },
    "politics": {
        "subjects": ["The prime minister", "The senate committee", "The opposition party",
                     "The newly elected president", "The government coalition", "The foreign ministry",
                     "Lawmakers", "The supreme court", "The parliamentary session", "The election commission"],
        "verbs": ["passed a new bill", "called for urgent reforms", "faced a no-confidence vote",
                  "announced a policy shift", "held an emergency meeting", "criticized the proposed legislation",
                  "signed a landmark agreement", "rejected the budget proposal", "launched an investigation",
                  "addressed the nation"],
        "extras": ["amid growing public pressure", "ahead of the upcoming elections",
                   "following weeks of negotiations", "in a televised address",
                   "as protests continued across the country", "according to government officials",
                   "in response to the crisis", "during a joint press conference",
                   "as tensions escalate", "after months of debate in parliament"],
        "entities": ["the United Nations", "the European Union", "Congress", "the White House", "NATO", "the cabinet", "the opposition leader", "the prime minister's office"]
    },
    "health": {
        "subjects": ["The health ministry", "A new clinical trial", "Researchers", "The hospital network",
                     "The vaccine rollout", "Public health officials", "The pharmaceutical company",
                     "A recent study", "The World Health Organization", "Doctors"],
        "verbs": ["reported a rise in cases", "approved a new treatment", "warned about a health risk",
                  "launched an awareness campaign", "published new findings", "recommended updated guidelines",
                  "announced a breakthrough drug", "called for increased funding",
                  "confirmed the effectiveness of the vaccine", "issued a public health advisory"],
        "extras": ["according to the latest data", "following extensive testing",
                   "as part of a nationwide initiative", "amid concerns over rising infections",
                   "in a statement released today", "to improve patient outcomes",
                   "after years of research", "as flu season approaches",
                   "in collaboration with international health bodies", "to address the growing health crisis"],
        "entities": ["the WHO", "the CDC", "Pfizer", "the Ministry of Health", "Johns Hopkins", "the FDA", "the Red Cross", "local hospitals"]
    },
}


GENERIC_SENTENCES = [
    "Officials say more details will be released in the coming days.",
    "The story is still developing and updates are expected soon.",
    "Many people online shared their reactions to the news.",
    "Experts say the situation could change quickly.",
    "It remains unclear how this will affect the wider community.",
    "Local sources confirmed the events but offered few additional details.",
    "The announcement comes after a difficult few months.",
    "Observers say the impact may be felt for years to come.",
]


def generate_article(category):
    v = VOCAB[category]
    sentences = []
    n_sentences = random.randint(3, 6)
    for _ in range(n_sentences):
        # Occasionally borrow from a related category or add a generic filler sentence,
        # to introduce realistic noise/overlap between classes.
        if random.random() < 0.15:
            other_cat = random.choice([c for c in CATEGORIES if c != category])
            ov = VOCAB[other_cat]
            subj, verb, extra, entity = (random.choice(ov["subjects"]), random.choice(ov["verbs"]),
                                          random.choice(ov["extras"]), random.choice(ov["entities"]))
        elif random.random() < 0.15:
            sentences.append(random.choice(GENERIC_SENTENCES))
            continue
        else:
            subj, verb, extra, entity = (random.choice(v["subjects"]), random.choice(v["verbs"]),
                                          random.choice(v["extras"]), random.choice(v["entities"]))

        templates = [
            f"{subj} {verb} {extra}, with {entity} closely involved in the developments.",
            f"{subj} {verb} {extra}.",
            f"According to reports, {subj.lower()} {verb} {extra}, drawing reactions from {entity}.",
            f"{entity} responded after {subj.lower()} {verb} {extra}.",
        ]
        sentences.append(random.choice(templates))
    return " ".join(sentences)


def generate_dataset(n_per_category=500):
    rows = []
    for category in CATEGORIES:
        for _ in range(n_per_category):
            text = generate_article(category)
            rows.append({"text": text, "category": category})
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = generate_dataset(n_per_category=500)
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "news_dataset.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} articles -> {out_path}")
