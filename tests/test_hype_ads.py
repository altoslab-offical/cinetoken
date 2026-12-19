from types import SimpleNamespace as S

from cinetoken.hype import ad_spans


def _s(t, text):
    return S(start=t, end=t + 3, text=text, words=[])


def test_a_sponsor_read_is_found_and_padded():
    sents = [_s(300, "Okay ready bro"), _s(305, "PrizePicks is number one, making lineups has never been better"),
             _s(330, "For all the new users, play your first $5 and get $150 in lineups"), _s(400, "this burger is crazy")]
    (a, b), = ad_spans(sents)
    assert a <= 305 - 10 and b >= 333 + 10 and b < 400


def test_one_stray_phrase_is_not_an_ad():
    assert ad_spans([_s(10, "bro you gotta sign up for the gym"), _s(200, "new users get nothing")]) == []
