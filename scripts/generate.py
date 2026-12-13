"""Generate factual answers and proposed atomic claims for manual labeling."""
import json
import logging
from pathlib import Path

from tqdm.auto import tqdm

from factcheck.config import parser_for, load_config
from factcheck.decompose import LLMDecomposer
from factcheck.generate import ChatModel
from factcheck.utils import batches, seed_everything

QUESTIONS = [
    "Where and when was Marie Curie born, and what were her major scientific achievements?",
    "What was Alan Turing's role during World War II, and what is the Turing test?",
    "What did Rosalind Franklin discover about DNA, and how did she study it?",
    "Who was Ibn al-Haytham, and what did he contribute to optics?",
    "Where was Nelson Mandela imprisoned, and when did he become president?",
    "What did Ada Lovelace write about Charles Babbage's Analytical Engine?",
    "Who was Murasaki Shikibu, and what work is she known for?",
    "What did Katherine Johnson do during NASA's early crewed spaceflight programs?",
    "Who was Wangari Maathai, and which organization did she found?",
    "What is C. V. Raman known for, and when did he receive the Nobel Prize?",
    "Who was Alexander Fleming, and when and how did he discover penicillin?",
    "What was Srinivasa Ramanujan's mathematical work, and where did he study in England?",
    "Where is Lake Baikal, how deep is it, and what makes it distinctive?",
    "Where is the Atacama Desert, and what conditions make it so dry?",
    "Where is the Strait of Malacca, and which waters does it connect?",
    "What are the capital and official languages of Switzerland?",
    "Where is Petra, and which civilization built it?",
    "Where is the Serengeti, and which animal migration is it known for?",
    "Where is Machu Picchu, and during which civilization was it built?",
    "What are the five North American Great Lakes, and which is largest by area?",
    "Where is Kilimanjaro, and how high is it?",
    "Which countries share the island of Hispaniola, and what are their capitals?",
    "Where is the Salar de Uyuni, and how did it form?",
    "Where is the Suez Canal, and which bodies of water does it connect?",
    "What is photosynthesis, and which gas does oxygenic photosynthesis release?",
    "Why do solar eclipses occur, and what is the difference between total and annular eclipses?",
    "What are the major differences between DNA and RNA?",
    "What are the roles of red blood cells and white blood cells?",
    "What is plate tectonics, and what causes subduction?",
    "What are the freezing and boiling points of pure water at standard pressure?",
    "What causes ocean tides, and how do spring tides differ from neap tides?",
    "What is the chemical composition of ozone, and where is the ozone layer?",
    "What causes the seasons on Earth?",
    "What is the speed of light in vacuum, and how is the meter defined using it?",
    "Which planets in the Solar System have rings?",
    "How old is Earth, and what evidence is used to estimate its age?",
    "How do vaccines train the immune system?",
    "When and where did the first modern Olympic Games happen?",
    "When was Magna Carta first issued, and which monarch agreed to it?",
    "When did the Berlin Wall open, and when did Germany reunify?",
    "Who led the Salt March, and when and why did it take place?",
    "When was the United Nations founded, and what replaced the League of Nations?",
    "What was the Treaty of Tordesillas, and which powers negotiated it?",
    "What was the significance of the Battle of Hastings, and when did it occur?",
    "Which mission first landed humans on the Moon, and who walked on its surface during that mission?",
    "How did the Haitian Revolution begin, and when did Haiti declare independence?",
    "What was the Meiji Restoration, and when did it begin?",
    "When and where did the first powered flight of the Wright brothers take place?",
    "What was the Silk Road, and which regions did its routes connect?",
    "When was the Indian Constitution adopted, and when did it take effect?",
]


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--questions", type=Path, help="Optional file with one question per line")
    parser.add_argument("--output", type=Path, default=Path("data/custom"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config, args.set)
    seed_everything(config.seed)
    questions = QUESTIONS if args.questions is None else [
        line.strip() for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    chat = ChatModel(config.generator_model, config.device, config.batch_size)
    decomposer = LLMDecomposer(chat)
    args.output.mkdir(parents=True, exist_ok=True)
    originals, claims = [], []
    groups = list(batches(questions[:args.limit], config.batch_size))
    for batch in tqdm(groups, desc="Generating and decomposing answers", unit="batch"):
        answers = chat.answer(batch)
        for question, answer, atoms in zip(batch, answers, decomposer.decompose_many(answers), strict=True):
            identifier = f"custom-{len(originals) + 1:03d}"
            originals.append({"answer_id": identifier, "question": question, "answer": answer})
            claims.extend({"answer_id": identifier, "claim": claim, "label": None,
                           "evidence_url": "", "notes": ""} for claim in atoms)
    for filename, records in (("answers.jsonl", originals), ("to_label.jsonl", claims)):
        destination = args.output / filename
        temp = destination.with_suffix(".jsonl.part")
        temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
        temp.replace(destination)
    logging.info("Wrote %d answers and %d claims to %s", len(originals), len(claims), args.output)


if __name__ == "__main__":
    main()
