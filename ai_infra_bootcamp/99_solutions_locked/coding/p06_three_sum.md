# p06 · 3Sum

## Hint 1
Fijar los tres índices cuesta O(n³). Si fijas **uno** de los números, el problema se reduce a "encontrar dos que sumen `-a`" (un Two Sum).
¿Qué cambia si el array está **ordenado**? ¿Puedes decidir, a partir del signo de la suma actual, qué extremo mover?

## Hint 2
Ordena el array. Para cada `i`, usa dos punteros `lo = i + 1` y `hi = n - 1`: si la suma es negativa avanza `lo`, si es positiva retrocede `hi`,
si es cero guarda la tripleta y mueve ambos. Los duplicados se evitan **saltando** valores repetidos: en `i` (si `nums[i] == nums[i-1]`)
y en `lo`/`hi` tras encontrar una tripleta. Si `nums[i] > 0` puedes parar.

## Solución
`sorted(nums)` y, para cada `i`, barrido de dos punteros sobre `nums[i+1:]`. La ordenación cuesta O(n log n) y los barridos O(n) cada uno, así que el
total es **O(n²)** en tiempo; memoria extra **O(1)** salvo la copia ordenada y la salida. La unicidad sale gratis de la ordenación: al
saltar los repetidos, cada tripleta de valores se genera una sola vez, sin necesidad de un `set` de tuplas.

Errores típicos: probar todas las tripletas (O(n³)); deduplicar con un `set` pero sin saltar duplicados, lo que mantiene O(n²) con
entradas aleatorias pero explota con «3000 ceros» (el barrido se repite para cada cero); al saltar duplicados de `i`, comparar con `nums[i + 1]` en vez de con
`nums[i - 1]` (pierdes `[-1, -1, 2]`, que usa el mismo valor dos veces); olvidar `lo < hi` en los `while` de salto de duplicados (índices fuera de rango);
comparar `nums[lo] == nums[lo - 1]` sin haber movido `lo` primero.

Variantes de entrevista: "3Sum Closest" (guardar la suma más cercana al objetivo); "4Sum" (un bucle más: O(n³)); "devuelve solo cuántas
tripletas hay" (contar con multiplicidades cuando hay valores repetidos); "¿y si no puedes ordenar?" (hash en lugar de dos punteros,
más memoria y más cuidado con los duplicados).
