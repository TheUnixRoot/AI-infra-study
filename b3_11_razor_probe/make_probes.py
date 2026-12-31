"""Cloze factual probes (ES + EN). The answer is the next token(s) after the prompt.

Hand-written; the teacher's own score on each probe is reported next to every student, so a wrong or
ambiguous probe lowers the teacher too and does not favour any variant.
"""
import json
from pathlib import Path

ES = """geo|La capital de Australia es la ciudad de| Canberra
geo|La capital de Canadá es la ciudad de| Ottawa
geo|La capital de Turquía es la ciudad de| Ankara
geo|La capital de Suiza es la ciudad de| Berna
geo|La capital de Marruecos es la ciudad de| Rabat
geo|La capital de Perú es la ciudad de| Lima
geo|La capital de Japón es la ciudad de| Tokio
geo|La capital de Egipto es la ciudad de| El Cairo
geo|El río que pasa por Sevilla es el| Guadalquivir
geo|El río que atraviesa Zaragoza es el| Ebro
geo|La montaña más alta del mundo es el monte| Everest
geo|El pico más alto de la España peninsular es el| Mulhacén
geo|El océano más grande de la Tierra es el océano| Pacífico
geo|El desierto cálido más grande del mundo es el desierto del| Sahara
lit|El autor de «Don Quijote de la Mancha» es Miguel de| Cervantes
lit|La novela «Cien años de soledad» fue escrita por Gabriel García| Márquez
lit|El autor de «La casa de Bernarda Alba» es Federico García| Lorca
lit|«Romeo y Julieta» es una obra de William| Shakespeare
lit|La obra «La Celestina» se atribuye a Fernando de| Rojas
lit|El autor de «La regenta» es Leopoldo Alas, conocido como| Clarín
lit|«Crimen y castigo» es una novela de Fiódor| Dostoievski
lit|El poeta chileno autor de «Veinte poemas de amor y una canción desesperada» es Pablo| Neruda
art|El cuadro «Las meninas» fue pintado por Diego| Velázquez
art|El «Guernica» es una obra del pintor Pablo| Picasso
art|La «Mona Lisa» fue pintada por Leonardo da| Vinci
art|El arquitecto de la Sagrada Familia de Barcelona es Antoni| Gaudí
art|Las «Cuatro estaciones» son una obra del compositor Antonio| Vivaldi
hist|Cristóbal Colón llegó a América en el año| 1492
hist|La Revolución francesa comenzó en el año| 1789
hist|La Guerra Civil española comenzó en el año| 1936
hist|La Segunda Guerra Mundial terminó en el año| 1945
hist|El muro de Berlín cayó en el año| 1989
hist|La Constitución española vigente se aprobó en el año| 1978
hist|El primer presidente de los Estados Unidos fue George| Washington
hist|El último emperador de los aztecas en Tenochtitlan antes de la conquista fue Cuauh
hist|El ser humano pisó la Luna por primera vez en el año| 1969
sci|El símbolo químico del oro es| Au
sci|El símbolo químico del hierro es| Fe
sci|El símbolo químico del sodio es| Na
sci|La fórmula química del agua es| H
sci|El planeta más cercano al Sol es| Mercurio
sci|El planeta más grande del sistema solar es| Júpiter
sci|El orgánulo celular encargado de producir ATP es la| mitocondria
sci|La teoría de la relatividad general fue formulada por Albert| Einstein
sci|La penicilina fue descubierta por Alexander| Fleming
sci|El autor de «El origen de las especies» es Charles| Darwin
sci|El gas más abundante en la atmósfera terrestre es el| nitrógeno
sci|La unidad de fuerza en el Sistema Internacional es el| newton
sci|El número atómico del carbono es| 6
tech|El núcleo del sistema operativo Linux fue creado por Linus| Torvalds
tech|La empresa que desarrolló la plataforma CUDA es| NVIDIA
tech|El lenguaje de programación Python fue creado por Guido van| Rossum
tech|La World Wide Web fue inventada por Tim Berners| -Lee
sport|El Real Madrid juega sus partidos como local en el estadio Santiago| Bernabéu
cine|La película «Todo sobre mi madre» fue dirigida por Pedro| Almodóvar
"""

EN = """geo|The capital of Australia is the city of| Canberra
geo|The capital of Brazil is| Brasília
geo|The capital of New Zealand is| Wellington
geo|The capital of Kenya is| Nairobi
geo|The capital of Norway is| Oslo
geo|The longest river in South America is the| Amazon
geo|Mount Kilimanjaro is located in the country of| Tanzania
geo|The Great Barrier Reef lies off the coast of| Australia
lit|The novel "Pride and Prejudice" was written by Jane| Austen
lit|The novel "Nineteen Eighty-Four" was written by George| Orwell
lit|"Moby-Dick" was written by Herman| Melville
lit|"The Old Man and the Sea" is a novel by Ernest| Hemingway
lit|The Harry Potter books were written by J. K.| Rowling
lit|"War and Peace" was written by Leo| Tolstoy
art|The painting "The Starry Night" was painted by Vincent van| Gogh
art|The sculpture "David" in Florence was carved by| Michelangelo
art|The composer of "The Magic Flute" is Wolfgang Amadeus| Mozart
art|The Ninth Symphony, with its "Ode to Joy", was composed by Ludwig van| Beethoven
hist|The Magna Carta was sealed in the year| 1215
hist|The Battle of Hastings was fought in the year| 1066
hist|The French emperor defeated at Waterloo was| Napoleon
hist|The first human to travel into space was Yuri| Gagarin
hist|The ship that carried the Pilgrims to America in 1620 was the| Mayflower
hist|The Roman general who crossed the Rubicon was Julius| Caesar
hist|The wall that divided a German city from 1961 to 1989 was in| Berlin
sci|The chemical symbol for potassium is| K
sci|The chemical symbol for silver is| Ag
sci|The hardest naturally occurring mineral is| diamond
sci|The powerhouse of the cell is the| mitochondria
sci|The speed of light in a vacuum is approximately 299,792| kilometers
sci|The scientist who formulated the three laws of motion was Isaac| Newton
sci|The double helix structure of DNA was described by Watson and| Crick
sci|The element with atomic number 1 is| hydrogen
sci|The process by which plants make food from sunlight is called| photosynthesis
sci|Marie Curie discovered the elements polonium and| radium
sci|The largest organ of the human body is the| skin
sci|The number of chromosomes in a typical human cell is| 46
tech|The co-founder of Microsoft alongside Paul Allen was Bill| Gates
tech|The company that makes the iPhone is| Apple
tech|The Turing machine is named after the mathematician Alan| Turing
tech|The C programming language was created by Dennis| Ritchie
tech|HTTP stands for Hypertext Transfer| Protocol
tech|The git version control system was originally written by Linus| Torvalds
cine|The film "Jaws" was directed by Steven| Spielberg
cine|The film "Psycho" was directed by Alfred| Hitchcock
sport|The Olympic Games of 1992 were held in the Spanish city of| Barcelona
"""

def build():
    out = []
    for lang, block in (("es", ES), ("en", EN)):
        for line in block.strip().splitlines():
            cat, prompt, answer = line.split("|") if line.count("|") == 2 else (None, None, None)
            if cat is None:
                continue
            out.append({"lang": lang, "cat": cat, "prompt": prompt, "answer": answer})
    return out

if __name__ == "__main__":
    p = Path(__file__).parent / "artifacts" / "factual_probes.json"
    probes = build()
    p.write_text(json.dumps(probes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(probes), "probes ->", p)
