//! Exact rational arithmetic for the Windows MSVC target unsupported by GMP.
//! Keep integers and ratios exact until an existing media boundary requests f64.
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::{cmp::Ordering, fmt, ops};

pub use num_bigint::BigInt as Integer;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rational(BigRational);

impl Rational {
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        BigRational::from_float(value).map(Self)
    }

    /// Match GMP `mpq_get_d` truncation toward zero, including subnormals.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        let Some(nearest) = self.0.to_f64() else {
            unreachable!("normalized integer ratios cannot produce NaN");
        };
        let Some(roundtrip) = BigRational::from_float(nearest) else {
            // A nearest conversion can overflow just below the first unrepresentable power.
            if self.0.numer().magnitude() < &(self.0.denom().magnitude() << 1024_usize) {
                return f64::MAX.copysign(nearest);
            }
            return nearest;
        };
        let truncated = if nearest > 0.0 && roundtrip > self.0 {
            nearest.next_down()
        } else if nearest < 0.0 && roundtrip < self.0 {
            nearest.next_up()
        } else {
            nearest
        };
        if truncated == 0.0 { 0.0 } else { truncated }
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(fmt)
    }
}

impl<T: Into<Integer>> From<(T, T)> for Rational {
    fn from((numerator, denominator): (T, T)) -> Self {
        Self(BigRational::new(numerator.into(), denominator.into()))
    }
}

macro_rules! from_integer {
    ($($type:ty),*) => {$(
        impl From<$type> for Rational {
            fn from(value: $type) -> Self {
                Self(BigRational::from_integer(value.into()))
            }
        }
    )*};
}

from_integer!(Integer, u8, i32, u32, i64, u64, usize);

impl PartialEq<i32> for Rational {
    fn eq(&self, other: &i32) -> bool {
        self == &Self::from(*other)
    }
}

impl PartialOrd<i32> for Rational {
    fn partial_cmp(&self, other: &i32) -> Option<Ordering> {
        Some(self.cmp(&Self::from(*other)))
    }
}

macro_rules! arithmetic {
    ($trait:ident, $method:ident, $op:tt) => {
        impl ops::$trait for Rational {
            type Output = Self;
            fn $method(self, other: Self) -> Self {
                Self(self.0 $op other.0)
            }
        }
    };
}

arithmetic!(Add, add, +);
arithmetic!(Sub, sub, -);
arithmetic!(Mul, mul, *);
arithmetic!(Div, div, /);

macro_rules! assign {
    ($trait:ident, $method:ident, $op:tt) => {
        impl ops::$trait for Rational {
            fn $method(&mut self, other: Self) {
                self.0 $op other.0;
            }
        }
    };
}

assign!(AddAssign, add_assign, +=);
assign!(MulAssign, mul_assign, *=);
assign!(DivAssign, div_assign, /=);
