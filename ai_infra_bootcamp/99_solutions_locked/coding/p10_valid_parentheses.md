# p10 · Valid Parentheses

## Hint 1
Mira `"([)]"`: hay un `(`, un `[`, un `)` y un `]`, los conteos cuadran y aun así no es válida. Cuando aparece un cierre,
¿con **qué** apertura debe emparejarse? ¿Cuál es la única que importa en ese momento?

## Hint 2
Usa una **pila** (una `list` con `append`/`pop`). Cada apertura se apila; cada cierre debe encontrar en la cima la
apertura de su mismo tipo (si la pila está vacía o la cima es de otro tipo, es inválida). Al terminar, la pila debe estar vacía.
Un diccionario `cierre -> apertura` evita escribir tres `if`.

## Solución
Una sola pasada con una pila: las aperturas se apilan y cada cierre desapila y comprueba el tipo. Es correcta porque el
último paréntesis abierto es siempre el primero que debe cerrarse (estructura LIFO). Tiempo **O(n)**, memoria **O(n)**
(el peor caso es una cadena de solo aperturas).

Errores típicos:
- Olvidar el caso de pila vacía al ver un cierre (`")"`, `"())"`): `stack.pop()` lanza `IndexError`.
- Olvidar comprobar la pila vacía al final (`"(("` devuelve `True` si solo miras los cierres).
- Contar aperturas y cierres de cada tipo: falla con `"([)]"` y con `")("`.
- `replace("()", "")` en bucle: es correcto, pero cuadrático; con decenas de miles de niveles de anidamiento es demasiado lento.
- Recursión para anidamientos profundos: se agota el límite de recursión de Python.

Variantes de entrevista: "¿y si además hay otros caracteres que se ignoran?", "devuelve el índice del primer error",
"longitud del prefijo válido más largo" (LeetCode 32, Longest Valid Parentheses) o "mínimo de caracteres a eliminar
para que sea válida" (LeetCode 1249).
