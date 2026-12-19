# Oscillateur de Van der Pol : équations

## Équation différentielle

$$\ddot{x} - \mu (1 - x^2)\,\dot{x} + x = 0$$

avec $\mu \geq 0$ le paramètre de non-linéarité (amortissement non linéaire).

## Système du premier ordre

On pose $y = \dot{x}$ :

$$\begin{cases} \dot{x} = y \\ \dot{y} = \mu (1 - x^2)\,y - x \end{cases}$$

## Points d'équilibre

Le seul point d'équilibre est l'origine $(0,0)$. Sa matrice jacobienne est :

$$J = \begin{pmatrix} 0 & 1 \\ -1 & \mu \end{pmatrix}$$

Sa trace vaut $\mu$ et son déterminant $1$. Pour $\mu > 0$, l'origine est instable : le système est repoussé vers un cycle limite.

## Cycle limite

- Pour $\mu \to 0$ : quasi-sinusoïdal, de période proche de $2\pi$.
- Pour $\mu$ grand : oscillations de relaxation, de période environ $(3 - 2\ln 2)\mu$.

## Méthode numérique

Résolution par Runge-Kutta d'ordre 4 (RK4), implémentée dans `main.py`.